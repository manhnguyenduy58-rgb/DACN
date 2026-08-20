"""
SUPERSEDED -- kept for reference, does not run as it stands.

Restored from commit 0a9427a for DFKM_POOLING_PLAN.md section 0.1.  It imports
the removed `adaptive_k_v2` layer, and it is single-seed with no statistics, so
nothing it prints can separate an effect from run-to-run noise (PROMPT.md section
0d: three arms 0.30 pp apart on one seed).  Use
`scripts/run_pooling_experiment.py --backbone mini_alexnet` instead.

Original docstring follows.

Mmax vs Mavg vs Adaptive-K-V2, on one model, one dataset, one seed.

The same head-to-head as run_three_pooling_comparison.py, but with the
experimental V2 layer in place of the original adaptive-K. Writes only to files
prefixed `three_pooling_v2_*` and builds the backbone inline, so the earlier
`three_pooling_50ep_*` results and the models/ package stay untouched.

  mmax             Fzooling(fzool_type='maxf',  K=10)   -- Eq. 7, K = num_classes
  mavg             Fzooling(fzool_type='wavgf', K=10)   -- Eq. 6, K = num_classes
  adaptive_k_v2    AdaptiveKFzoolingV2, learnable q initialised at 6.0,
                   per-location mask, K in [2, 10]

Why that V2 configuration: diagnose_k_gain.py showed the sensor's gain is q*r and
that the paper's q=2 leaves entropy at 84-92% of its ceiling, while
diagnose_k_discrimination.py showed a layer-level K cannot move more than
~0.06 clusters between batches no matter how well it is tuned. Change (A) fixes
the operating point and change (B) stops the signal being averaged away, so the
full method uses both. Run run_adaptive_k_v2_experiment.py for the A/B ablation.

Run with: python -m cnn_poolings.scripts.run_three_pooling_v2
          python -m cnn_poolings.scripts.run_three_pooling_v2 --epochs 15
"""
import argparse
import gc
import json
import random
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, fbeta_score

from ..data import load_dataset
from ..data_splits import get_data_splits
from ..pooling_layers import Fzooling
from ..pooling_layers.adaptive_k_v2 import AdaptiveKFzoolingV2, initialize_centers_v2
from ..callbacks import TemperatureAnnealing

SEED = 42
K_MIN, K_MAX = 2, 10
Q_INIT = 6.0

for _gpu in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass


def parse_args():
    ap = argparse.ArgumentParser(description='mmax vs mavg vs adaptive_k_v2')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--dataset', default='cifar10')
    ap.add_argument('--num-clusters', type=int, default=10,
                    help='fixed K for mmax/mavg; the paper uses K = num_classes')
    ap.add_argument('--out-prefix', default='three_pooling_v2')
    return ap.parse_args()


def prepare_data(dataset, seed):
    x, y = load_dataset(dataset)
    x = x.astype(np.float32) / 255.0
    return get_data_splits(x, y, split=0.6, random_state=seed)[0]


def build_model(method, input_shape, num_classes, num_clusters):
    """Mini-AlexNet mirroring models/mini_alexnet.py with batch_norm=True."""
    def pool():
        if method == 'mmax':
            return Fzooling(num_clusters=num_clusters, fzool_type='maxf', m=2.0,
                            pool_size=(2, 2), strides=(2, 2))
        if method == 'mavg':
            return Fzooling(num_clusters=num_clusters, fzool_type='wavgf', m=2.0,
                            pool_size=(2, 2), strides=(2, 2))
        return AdaptiveKFzoolingV2(k_min=K_MIN, k_max=K_MAX, fzool_type='wavgf',
                                   q_init=Q_INIT, learnable_q=True,
                                   mask_mode='location', normalize_input=True,
                                   temperature=1.0,
                                   pool_size=(2, 2), strides=(2, 2))

    L = tf.keras.layers
    return tf.keras.Sequential([
        L.Conv2D(64, 5, activation='relu', padding='same', input_shape=input_shape),
        pool(), L.BatchNormalization(),
        L.Conv2D(128, 5, activation='relu', padding='same'),
        pool(), L.BatchNormalization(),
        L.Conv2D(256, 3, activation='relu', padding='same'),
        pool(), L.BatchNormalization(),
        L.Flatten(),
        L.Dense(512, activation='relu'), L.Dropout(0.5),
        L.Dense(256, activation='relu'), L.Dropout(0.5),
        L.Dense(num_classes, activation='softmax'),
    ])


class V2Monitor(tf.keras.callbacks.Callback):
    """Per-epoch H, K(t) and q for each V2 pooling stage."""

    def __init__(self):
        super().__init__()
        self.history = {'h': [], 'k': [], 'q': []}

    def on_epoch_end(self, epoch, logs=None):
        layers = [l for l in self.model.layers if isinstance(l, AdaptiveKFzoolingV2)]
        if not layers:
            return
        h = [l.current_h_layer() for l in layers]
        k = [l.current_k_soft() for l in layers]
        q = [l.current_q() for l in layers]
        for key, val in (('h', h), ('k', k), ('q', q)):
            self.history[key].append(val)
        print('   ' + ' | '.join(f'S{i}: H={a:.3f} K={b:.2f} q={c:.2f}'
                                 for i, (a, b, c) in enumerate(zip(h, k, q), 1)))


def location_k_spread(model, x, n=64):
    """p5 / mean / p95 of the per-location K at each V2 stage, after training."""
    out = []
    for l in (m for m in model.layers if isinstance(m, AdaptiveKFzoolingV2)):
        act = tf.keras.Model(model.inputs, l.input)(x[:n], training=False)
        # Reproduce the layer's own pre-mask pipeline: the entropy that drives
        # K(t) is measured on the normalised activations, with the same q the
        # layer currently holds.
        act = l.normalize(act)
        u = l._memberships_q(act, l.centers, l.k_max, 1e-6, l._q())
        h = -tf.reduce_sum(u * tf.math.log(u + 1e-6), axis=-1)
        k = l._k_soft(h).numpy().ravel()
        p5, p95 = np.percentile(k, [5, 95])
        out.append((float(p5), float(k.mean()), float(p95)))
    return out


def train_one(method, data, args, num_classes):
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = data
    tf.keras.utils.set_random_seed(args.seed)

    model = build_model(method, x_tr.shape[1:], num_classes, args.num_clusters)
    model.compile(loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.25),
                  optimizer=tf.keras.optimizers.Adam(learning_rate=4e-4),
                  metrics=['accuracy'])

    callbacks = [tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.1, patience=3, cooldown=4, min_lr=1e-12, verbose=1)]

    monitor = None
    if method == 'adaptive_k_v2':
        model(x_tr[:1], training=False)
        # Centers have to be fitted before the first gradient step, in the same
        # normalised frame the distances are measured in -- otherwise the initial
        # memberships are arbitrary and q has nothing sensible to sharpen.
        initialize_centers_v2(model, x_tr, method='quantile',
                              seed=args.seed, max_samples=128)
        callbacks.append(TemperatureAnnealing(t_start=1.0, t_end=0.1,
                                              epochs=args.epochs, verbose=False))
        monitor = V2Monitor()
        callbacks.append(monitor)

    print(f'\n{"=" * 78}\n> {method.upper()}\n{"=" * 78}')
    t0 = time.perf_counter()
    hist = model.fit(x_tr, y_tr, validation_data=(x_va, y_va),
                     epochs=args.epochs, batch_size=args.batch_size,
                     callbacks=callbacks, verbose=2)
    train_s = time.perf_counter() - t0

    spread = location_k_spread(model, x_te) if method == 'adaptive_k_v2' else None
    y_hat = np.argmax(model.predict(x_te, batch_size=args.batch_size, verbose=0), axis=1)
    y_true = np.argmax(y_te, axis=1)

    # Weights are a convenience for later inspection, not a checkpoint to
    # restore -- nothing in this script reloads them.
    try:
        model.save_weights(f'{args.out_prefix}_{method}.weights.h5')
    except Exception as exc:
        print(f'  [warn] could not save weights for {method}: {exc}')

    result = {
        'method': method,
        'acc': accuracy_score(y_true, y_hat) * 100,
        'f1': fbeta_score(y_true, y_hat, beta=1, average='weighted') * 100,
        'best_val_acc': max(hist.history['val_accuracy']) * 100,
        'final_train_acc': hist.history['accuracy'][-1] * 100,
        'train_s': train_s,
        'monitor': monitor.history if monitor else None,
        'loc_spread': spread,
    }

    # Keras keeps the previous graph alive between methods; dropping the model
    # and clearing the session keeps peak GPU memory flat across the three runs.
    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return result


def run():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    print('\n' + '=' * 78)
    print('MMAX vs MAVG vs ADAPTIVE_K_V2  (identical model / data / seed)')
    print(f'mini_alexnet | {args.dataset} | seed={args.seed} | epochs={args.epochs} | batch='
          f'{args.batch_size}')
    print(f'K(mmax,mavg)={args.num_clusters} fixed | K(v2) in ['
          f'{K_MIN},{K_MAX}] per location, q init {Q_INIT} learnable')
    print(f'GPU: {tf.config.list_physical_devices("GPU")}')
    print('=' * 78)

    data = prepare_data(args.dataset, args.seed)
    (x_tr, _), (x_va, _), (x_te, y_te) = data
    num_classes = y_te.shape[1]
    print(f'train={len(x_tr)}  val={len(x_va)}  test={len(x_te)}  classes={num_classes}')

    results = [train_one(m, data, args, num_classes)
               for m in ('mmax', 'mavg', 'adaptive_k_v2')]


    print('\n' + '=' * 78)
    print('RESULTS')
    print('=' * 78)
    rows = []
    for r in results:
        mon = r['monitor']
        rows.append({
            'Pooling': r['method'],
            'Test Acc (%)': round(r['acc'], 2),
            'Test F1 (%)': round(r['f1'], 2),
            'Best Val (%)': round(r['best_val_acc'], 2),
            'Final Train (%)': round(r['final_train_acc'], 2),
            'Train (s)': round(r['train_s'], 1),
            'K': str([f'{v:.2f}' for v in mon['k'][-1]]) if mon
                 else str(args.num_clusters),
        })
    df = pd.DataFrame(rows)
    print('\n' + df.to_string(index=False))

    base = df.loc[df.Pooling == 'mavg', 'Test Acc (%)'].iloc[0]
    for m in ('mmax', 'adaptive_k_v2'):
        v = df.loc[df.Pooling == m, 'Test Acc (%)'].iloc[0]
        print(f'  {m} vs mavg: {v - base:+.2f} pp')
    print('  (one seed: treat gaps under ~1 pp as noise)')

    v2 = next((r for r in results if r['monitor']), None)
    if v2:
        print(f'\n{"-" * 78}\nADAPTIVE_K_V2 DETAIL\n{"-" * 78}')
        first_q = np.array(v2['monitor']['q'][0])
        last_q = np.array(v2['monitor']['q'][-1])
        drift = np.abs(last_q - first_q).max()
        print(f'  q per stage : {[f"{v:.3f}" for v in first_q]} -> '
              f'{[f"{v:.3f}" for v in last_q]}  (max drift {drift:.4f}, '
              f'{"moved" if drift > 0.05 else "essentially frozen"})')
        print(f'  K(t) mean   : {[f"{v:.2f}" for v in v2["monitor"]["k"][-1]]}')
        print('\n  per-location K at test time (p5 / mean / p95):')
        for i, s in enumerate(v2['loc_spread'], 1):
            print(f'    stage {i}: {s[0]:.2f} / {s[1]:.2f} / {s[2]:.2f}   (spread '
                  f'{s[2] - s[0]:.2f} clusters)')
        print('\n  The p95-p5 spread is the number that matters: it says how much the')
        print('  budget really varies across an image. A fixed-K layer would show 0.')


    df.to_csv(f'{args.out_prefix}_accuracy.csv', index=False)
    print(f'\nSaved -> {args.out_prefix}_accuracy.csv')

    if v2:
        mon = v2['monitor']
        traj = []
        for e, (h, k, q) in enumerate(zip(mon['h'], mon['k'], mon['q']), 1):
            row = {'epoch': e}
            for i, (a, b, c) in enumerate(zip(h, k, q), 1):
                row[f'H_s{i}'], row[f'K_s{i}'], row[f'q_s{i}'] = round(a, 4), round(b, 3), round(c, 3)
            traj.append(row)
        pd.DataFrame(traj).to_csv(f'{args.out_prefix}_k_trajectory.csv', index=False)
        print(f'Saved -> {args.out_prefix}_k_trajectory.csv')

    with open(f'{args.out_prefix}_summary.json', 'w') as f:
        json.dump({
            'model': 'mini_alexnet', 'dataset': args.dataset, 'seed': args.seed,
            'epochs': args.epochs, 'batch_size': args.batch_size,
            'k_range_v2': [K_MIN, K_MAX], 'q_init_v2': Q_INIT,
            'num_clusters_fixed': args.num_clusters,
            'results': [{k: v for k, v in r.items() if k != 'monitor'} for r in results],
        }, f, indent=2, default=float)
    print(f'Saved -> {args.out_prefix}_summary.json\n')
    return df


if __name__ == '__main__':
    run()
