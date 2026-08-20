"""
Mechanism diagnostics on one batch (DFKM_POOLING_PLAN.md section 8.3).

The lesson of ADAPTIVE_V2_REVIEW.md is that accuracy is the WORST instrument
available here: sigma_paired was 1.46 pp, three times the effect being chased, and
a 20-seed sweep still returned a CI containing 0.  The mechanism measurements
answered the same question in minutes -- `out_delta` = 0.36% said the routing was
inert long before any sweep could.

Five quantities, per pooling stage, on a single real batch:

  out_delta      how much the output changes when the memberships are replaced by
                 a uniform vector.  This is what the routing is worth.  Below 1%
                 the arm is fixed-p Lp pooling in disguise -- stop and say so.
  H(u)/log K     membership entropy.  0 means collapsed to one-hot, 1 means
                 uniform; both ends are degenerate.
  grad centers   reference points from section 8.1: 1.1e-4 with p_k = 4.0 +- 0.1,
                 9.9e-4 with geomspace(1, 10).
  grad lambda    ~0 means lambda is a constant wearing a learnable label.
  p_map CV       spread of the routed exponent.  Below 1% repeats the old block.

Measured at initialisation unless --weights is given; the layer has not learned
anything yet, so this bounds what the routing could be worth at the START of
training, which is where a mechanism that never moves is diagnosed.

    python -m cnn_poolings.scripts.diagnose_mechanism --backbone lenet5 \
        --dataset cifar10 --arms mavg 'mavg[m=1.25]' dfkm dfkm_aux
"""
import argparse

import numpy as np
import pandas as pd
import tensorflow as tf

from ..data_splits import prepare_splits
from ..pooling_layers import DFKMPooling, Fzooling, OracleLpPooling2D
from ..pooling_layers.lp_core import normalised_lp_pool, window_validity
from .run_pooling_experiment import build_model, resolve_arm

EPS = 1e-6


def memberships_of(layer, act):
    """
    u at every location, for either layer type.

    DFKMPooling exposes this; Fzooling does not, so the paper's Eq. 4 is mirrored
    here -- softmax(-q log d), the same stable form the layer itself uses.
    """
    if isinstance(layer, DFKMPooling):
        return layer.memberships(act)[0]
    B, H, W, C = (tf.shape(act)[0], tf.shape(act)[1], tf.shape(act)[2], tf.shape(act)[3])
    x = tf.expand_dims(tf.reshape(act, [B, H * W, C]), 2)
    centers = tf.reshape(layer.centers, [1, 1, layer.num_clusters, C])
    d = tf.sqrt(tf.reduce_sum(tf.square(x - centers), axis=-1) + EPS * EPS)
    d = tf.reshape(d, [B, H, W, layer.num_clusters])
    q = 2.0 / (layer.m - 1.0)
    return tf.nn.softmax(-q * tf.math.log(d), axis=-1)


def p_k_of(layer):
    return layer.p_min + tf.sigmoid(layer.p_raw) * (layer.p_max - layer.p_min)


def uniform_output(layer, act):
    """
    What the layer would emit if every membership were 1/K.

    For DFKMPooling this goes through the layer's own `route_output`, so the
    reference is the real operator with the routing silenced -- including the M1
    affine and M2 spatial channels, where a hand-rolled Lp reference would be
    measuring the wrong thing entirely.  Fzooling has no such hook and only ever
    has the exponent channel, so for it the reference is fixed-p Lp at mean(p_k),
    which is exactly what uniform memberships produce there.
    """
    if hasattr(layer, 'route_output'):
        u = tf.ones_like(act[..., :1]) * tf.ones((1, 1, 1, layer.num_clusters),
                                                 dtype=act.dtype)
        return layer.route_output(act, u / float(layer.num_clusters))

    p_bar = tf.reduce_mean(p_k_of(layer))
    patches = tf.image.extract_patches(
        images=act,
        sizes=[1, layer.pool_size[0], layer.pool_size[1], 1],
        strides=[1, layer.strides[0], layer.strides[1], 1],
        rates=[1, 1, 1, 1], padding=layer.padding)
    B = tf.shape(act)[0]
    oh, ow = tf.shape(patches)[1], tf.shape(patches)[2]
    win = layer.pool_size[0] * layer.pool_size[1]
    C = tf.shape(act)[-1]
    patches = tf.reshape(patches, (B, oh, ow, win, C))
    return normalised_lp_pool(
        tf.math.log(tf.abs(patches) + EPS), p_bar, p_bar, win, axis=3,
        valid=window_validity(act, layer.pool_size, layer.strides, layer.padding, win))


def stage_metrics(model, layer, x):
    act = tf.keras.Model(model.inputs, layer.input)(x, training=False)
    out = layer(act)
    u = memberships_of(layer, act)

    h = -tf.reduce_sum(u * tf.math.log(u + EPS), axis=-1)
    u_pooled = tf.nn.avg_pool2d(u, ksize=layer.pool_size, strides=layer.strides,
                                padding=layer.padding)

    # In M2 the exponent branch is not evaluated, so there is no p_map to report.
    if getattr(layer, 'output_mode', 'exponent') == 'spatial':
        pm = np.array([np.nan])
    else:
        p_k = p_k_of(layer)
        if getattr(layer, 'fzool_type', 'wavgf') == 'wavgf':
            p_map = tf.reduce_sum(u_pooled * tf.reshape(p_k, (1, 1, 1, -1)), axis=-1)
        else:
            p_map = tf.gather(p_k, tf.argmax(u_pooled, axis=-1))
        pm = p_map.numpy()

    ref = uniform_output(layer, act)
    denom = tf.reduce_mean(tf.abs(out)) + EPS
    out_delta = float((tf.reduce_mean(tf.abs(out - ref)) / denom).numpy())

    return {
        'out_delta_pct': 100 * out_delta,
        'H_norm': float(tf.reduce_mean(h).numpy() / np.log(layer.num_clusters)),
        'p_map_min': float(np.min(pm)), 'p_map_max': float(np.max(pm)),
        'p_map_cv_pct': 100 * float(np.std(pm) / (abs(np.mean(pm)) + EPS)),
        'lambda': layer.current_lambda() if isinstance(layer, DFKMPooling) else float('nan'),
    }


def gradient_norms(model, x, y, loss_fn):
    """||dL/dtheta|| for the routing parameters, through the real loss."""
    watched = {}
    stage = 0
    for layer in model.layers:
        if isinstance(layer, (Fzooling, DFKMPooling)):
            stage += 1
            watched[f'centers_s{stage}'] = layer.centers
            watched[f'p_raw_s{stage}'] = layer.p_raw
            if isinstance(layer, DFKMPooling):
                watched[f'lambda_raw_s{stage}'] = layer.lambda_raw
    with tf.GradientTape() as tape:
        pred = model(x, training=False)
        loss = loss_fn(y, pred) + tf.add_n(model.losses) if model.losses \
            else loss_fn(y, pred)
    grads = tape.gradient(loss, watched)
    return {k: (float(tf.norm(g).numpy()) if g is not None else float('nan'))
            for k, g in grads.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backbone', choices=('lenet5', 'mini_alexnet'), default='lenet5')
    ap.add_argument('--dataset', default='cifar10')
    ap.add_argument('--split-mode', choices=('official', 'legacy'), default='official')
    ap.add_argument('--arms', nargs='+', default=['mavg', 'dfkm'])
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--seed', type=int, default=100)
    ap.add_argument('--num-clusters', type=int, default=10)
    ap.add_argument('--m', type=float, default=2.0)
    ap.add_argument('--p-init', choices=('default', 'linspace', 'geomspace'),
                    default='default')
    ap.add_argument('--p-lo', type=float, default=1.0)
    ap.add_argument('--p-hi', type=float, default=4.0)
    ap.add_argument('--label-smoothing', type=float, default=0.25)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    (train, _, _), split_hash = prepare_splits(args.dataset, split_mode=args.split_mode)
    x = tf.convert_to_tensor(train[0][:args.batch])
    y = tf.convert_to_tensor(train[1][:args.batch])
    loss_fn = tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=args.label_smoothing)

    print(f'\n{args.backbone} | {args.dataset} | split {split_hash} | '
          f'batch {args.batch} | at initialisation, seed {args.seed}\n')

    rows = []
    for spec in args.arms:
        cfg = resolve_arm(spec, args)
        tf.keras.utils.set_random_seed(args.seed)
        model = build_model(cfg, args.backbone, x.shape[1:], y.shape[1])
        model(x[:1], training=False)

        grads = gradient_norms(model, x, y, loss_fn)
        stage = 0
        for layer in model.layers:
            if isinstance(layer, (Fzooling, DFKMPooling)):
                stage += 1
                row = {'arm': spec, 'stage': stage}
                row.update(stage_metrics(model, layer, x))
                row['grad_centers'] = grads.get(f'centers_s{stage}', float('nan'))
                row['grad_p_raw'] = grads.get(f'p_raw_s{stage}', float('nan'))
                row['grad_lambda_raw'] = grads.get(f'lambda_raw_s{stage}', float('nan'))
                rows.append(row)
            elif isinstance(layer, OracleLpPooling2D):
                stage += 1
                rows.append({'arm': spec, 'stage': stage,
                             'out_delta_pct': float('nan'), 'H_norm': float('nan'),
                             'p_map_min': layer.current_p(),
                             'p_map_max': layer.current_p(),
                             'p_map_cv_pct': float('nan'), 'lambda': float('nan'),
                             'grad_centers': float('nan'),
                             'grad_p_raw': float('nan'),
                             'grad_lambda_raw': float('nan')})
        tf.keras.backend.clear_session()

    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(df.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    print('\n  out_delta < 1%  -> the memberships do not reach the output; the arm '
          'is fixed-p Lp pooling with extra steps.')
    print('  grad centers reference (section 8.1): 1.1e-4 flat p_k, 9.9e-4 spread p_k.')
    if args.out:
        df.to_csv(args.out, index=False)
        print(f'\nSaved -> {args.out}')


if __name__ == '__main__':
    main()
