"""
SUPERSEDED -- kept for reference, does not run as it stands.

Restored from commit 0a9427a for DFKM_POOLING_PLAN.md section 0.1.  It imports
`pooling_layers.adaptive_k_v2` and `callbacks.TemperatureAnnealing`, both removed
with the V2 extension, so it raises ImportError; and its data path merges the
official test set into the training pool while re-drawing the split per seed,
which is the defect PROMPT.md section 1b exists to fix.

Use `scripts/run_pooling_experiment.py`, which keeps the parts of this design that
worked -- arm presets with inline overrides, one seed loop per process, a
checkpoint CSV after every run, paired statistics against a named baseline -- on
the corrected split protocol.

Original docstring follows.

Mmax vs Mavg vs Adaptive-K-V2, on LeNet-5 + CIFAR-10.

Originally a single-seed, three-way comparison on the LeNet-5 backbone (the
Mini-AlexNet twin lives in run_three_pooling_v2.py).  It now also runs the
staged ablation protocol from ADAPTIVE_V2_REVIEW.md section 6, because a single
seed could not separate a real V2 regression from run-to-run noise: the two
legacy LeNet runs disagreed with themselves by 0.55-0.89 pp, which is larger
than the V2-vs-Mavg gap they were being used to argue about.

  mmax             Fzooling(fzool_type='maxf',  K=10)   -- Eq. 7, K = num_classes
  mavg             Fzooling(fzool_type='wavgf', K=10)   -- Eq. 6, K = num_classes
  v2_rank          AdaptiveKFzoolingV2, per-location mask on membership RANKS
  v2_index         the same, gating cluster INDICES (legacy, pre-fix behaviour)
  v2_none          mask_mode='none' -- same q / normalisation / centers / p_k,
                   adaptive mask removed, so the mask is the only difference
  v2_layer         one K(t) per layer instead of per location
  v2               whatever --mask-mode / --mask-order / --q-init say

Protocol step 1 is `v2_none` against `v2_rank` at a FIXED temperature with no
annealing and a fixed LR schedule, over at least five paired seeds:

  python -m cnn_poolings.scripts.run_three_pooling_v2_lenet5 \
      --arms mavg v2_none v2_rank --seeds 42 43 44 45 46 \
      --temperature 0.5 --no-anneal --lr-schedule fixed

Every arm sees the same seed, the same split and the same initial weights, so
the per-seed differences are paired; the summary reports mean, standard
deviation, the paired difference against --baseline and its 95% CI rather than
ranking anything on one run.  ReduceLROnPlateau is still available via
`--lr-schedule plateau`, but it hands different arms different optimisation
budgets, so it is not the default for an ablation.

Legacy invocation (three arms, one seed, plateau LR) stays available:

  python -m cnn_poolings.scripts.run_three_pooling_v2_lenet5 \
      --arms mmax mavg v2_rank --seeds 42 --lr-schedule plateau

Note that `v2_rank` is NOT bit-compatible with the results produced before the
mask fix -- use `v2_index` for that -- so old CSVs are not directly comparable.
"""
import argparse
import gc
import hashlib
import json
import random
import re
import time
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats
from sklearn.metrics import accuracy_score, fbeta_score

from ..data import load_dataset
from ..data_splits import get_data_splits
from ..pooling_layers import Fzooling
from ..pooling_layers.adaptive_k_v2 import AdaptiveKFzoolingV2, initialize_centers_v2
from ..callbacks import TemperatureAnnealing

SEED = 42
K_MIN, K_MAX = 2, 10
Q_INIT = 6.0

# An arm is one pooling configuration.  A preset pins whatever defines that arm's
# identity; anything it leaves open falls back to the --flags, and an inline
# [override] beats both.  Pinning is what stops a sweep silently comparing two
# arms that differ in more than one thing.
#
# The three current V2 arms share TUNED_P so that mask_mode is the only thing
# separating them.  Those values are not arbitrary: p_map is a convex combination
# of the p_k, so it cannot leave [min p_k, max p_k], and the library default puts
# every p_k at 4.0 +- 0.1 -- which caps the whole adaptive mechanism at 0.36% of
# the output.  Spreading them fixes that, but the spread has to stay inside the
# useful exponent range: a geomspace(1, 10) spread puts 4 of 10 clusters above
# p=4 and measured 0.94 pp WORSE than mavg over 5 paired seeds, CI
# [-1.63, -0.26], p=0.019 -- the only statistically significant result in the
# whole sweep.  geomspace(1, 4) keeps every cluster in the flat, safe region.
#
# 'v2_index' deliberately keeps the old p_k so it still reproduces the legacy run.
TUNED_P = {'p_init': 'geomspace', 'p_lo': 1.0, 'p_hi': 4.0, 'p_per_channel': True}

ARMS = {
    'mmax':          {'kind': 'fzooling', 'fzool_type': 'maxf'},
    'mavg':          {'kind': 'fzooling', 'fzool_type': 'wavgf'},
    'v2':            {'kind': 'v2'},
    'adaptive_k_v2': {'kind': 'v2'},
    'v2_rank':       {'kind': 'v2', 'mask_mode': 'location',
                      'mask_order': 'membership', **TUNED_P},
    'v2_none':       {'kind': 'v2', 'mask_mode': 'none', **TUNED_P},
    'v2_layer':      {'kind': 'v2', 'mask_mode': 'layer',
                      'mask_order': 'membership', **TUNED_P},
    'v2_index':      {'kind': 'v2', 'mask_mode': 'location', 'mask_order': 'index'},
}

for _gpu in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass


def parse_args():
    ap = argparse.ArgumentParser(
        description='mmax vs mavg vs adaptive_k_v2 on LeNet-5, with the staged '
                    'ablation protocol from ADAPTIVE_V2_REVIEW.md section 6')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--seeds', type=int, nargs='+', default=[SEED],
                    help='paired seeds; every arm is run once per seed on the '
                         'same split and the same initial weights')
    ap.add_argument('--arms', nargs='+', default=['mmax', 'mavg', 'v2_rank'],
                    help='pooling configurations to compare.  Either a preset '
                         f'({", ".join(sorted(ARMS))}) or a preset with inline '
                         'overrides, e.g. v2_rank[p_init=geomspace,q_init=12]')
    ap.add_argument('--baseline', default='mavg',
                    help='arm the paired differences are measured against')
    ap.add_argument('--dataset', default='cifar10')
    ap.add_argument('--num-clusters', type=int, default=10,
                    help='fixed K for mmax/mavg; the paper uses K = num_classes')

    v2 = ap.add_argument_group('adaptive-K V2')
    v2.add_argument('--mask-mode', choices=('location', 'none', 'layer'),
                    default='location', help="only used by the bare 'v2' arm")
    v2.add_argument('--mask-order', choices=('membership', 'index'),
                    default='membership', help="only used by the bare 'v2' arm")
    v2.add_argument('--temperature', type=float, default=1.0,
                    help='soft-mask temperature; protocol step 1 uses 0.5 or 1.0')
    v2.add_argument('--q-init', type=float, default=Q_INIT)
    v2.add_argument('--fixed-q', action='store_true',
                    help='hold q at --q-init instead of learning it (protocol step 2)')
    v2.add_argument('--center-init', choices=('quantile', 'sample'), default='quantile')
    v2.add_argument('--p-init', choices=('default', 'linspace', 'geomspace'),
                    default='default',
                    help="spread of the per-cluster Lp exponents.  'default' "
                         'starts every p_k at (p_min+p_max)/5 = 4.0 +- 0.1, which '
                         'traps p_map -- a convex combination of the p_k -- inside '
                         'a +-0.2 band and leaves the routing worth <1%% of the '
                         'output.  linspace/geomspace spread them over [--p-lo, --p-hi].')
    v2.add_argument('--p-lo', type=float, default=1.0)
    v2.add_argument('--p-hi', type=float, default=4.0,
                    help='upper end of the p_k spread.  Keep it at 4: accuracy '
                         'is flat for p in [1, 4] but falls off a cliff above '
                         'it (fixed p=6 measured 2.8 pp below fixed p=1), and a '
                         'spread reaching p=10 was the only configuration that '
                         'lost to mavg significantly')
    v2.add_argument('--p-per-channel', action='store_true',
                    help='give every channel its own pooling exponent, p_raw '
                         '(K, C) instead of (K,).  The scalar p_map is flat in '
                         'accuracy across p in [1, 4], so widening what the '
                         'router can say is the remaining lever')
    v2.add_argument('--pool-mode', choices=('exponent', 'mixture'), default='exponent',
                    help="'exponent' pools once at the membership-averaged "
                         "exponent (original); 'mixture' pools once per cluster "
                         'and mixes, making the routing a first-order effect')
    v2.add_argument('--v2-fzool', choices=('wavgf', 'maxf'), default='wavgf',
                    help="'maxf' selects p_map by argmax, which maximises its "
                         'range but blocks every gradient to the centers and q')
    v2.add_argument('--no-anneal', action='store_true',
                    help='do not anneal the temperature; required for step 1')
    v2.add_argument('--anneal-to', type=float, default=0.1)

    opt = ap.add_argument_group('optimisation')
    opt.add_argument('--lr', type=float, default=4e-4)
    opt.add_argument('--lr-schedule', choices=('fixed', 'cosine', 'plateau'),
                     default='fixed',
                     help="'fixed' gives every arm the same budget; 'plateau' "
                          'reproduces the legacy ReduceLROnPlateau run')
    opt.add_argument('--label-smoothing', type=float, default=0.25)
    opt.add_argument('--deterministic', action='store_true',
                     help='enable op determinism.  Without it, re-running the '
                          'SAME arm at the SAME seed moves the test accuracy by '
                          '0.4 pp on average and up to 2.3 pp (measured), which '
                          'breaks the pairing and swamps every effect this '
                          'script is used to compare')

    out = ap.add_argument_group('output')
    out.add_argument('--out-prefix', default='three_pooling_v2_lenet5')
    out.add_argument('--probe-size', type=int, default=256,
                     help='held-out batch used for the per-epoch V2 diagnostics; '
                          '0 disables them')
    out.add_argument('--save-weights', action='store_true')
    return ap.parse_args()


def _flag(v):
    return str(v).lower() not in ('0', 'false', 'no')


# Keys an inline arm spec may override, with the cast to apply to the string.
ARM_KEYS = {
    'p_init': str, 'p_lo': float, 'p_hi': float, 'q_init': float,
    'temperature': float, 'mask_mode': str, 'mask_order': str,
    'fzool_type': str, 'center_init': str, 'k_min': int, 'k_max': int,
    'pool_mode': str, 'num_clusters': int, 'm': float,
    'learnable_q': _flag, 'normalize_input': _flag, 'p_per_channel': _flag,
}


def parse_arm_spec(spec):
    """'v2_rank[p_init=geomspace,q_init=12]' -> ('v2_rank', {...})."""
    name, sep, rest = spec.partition('[')
    if name not in ARMS:
        raise ValueError(f'unknown arm {name!r}; choose from {sorted(ARMS)}')
    overrides = {}
    if sep:
        if not rest.endswith(']'):
            raise ValueError(f'malformed arm spec {spec!r}: missing closing "]"')
        for item in filter(None, rest[:-1].split(',')):
            key, _, value = item.partition('=')
            key = key.strip()
            if key not in ARM_KEYS:
                raise ValueError(f'unknown key {key!r} in {spec!r}; '
                                 f'allowed: {sorted(ARM_KEYS)}')
            overrides[key] = ARM_KEYS[key](value.strip())
    return name, overrides


def p_init_values(kind, lo, hi, k):
    """
    Starting values for the K per-cluster Lp exponents.

    p_map = sum_k u_k p_k is a convex combination, so it can never leave
    [min p_k, max p_k].  The library default puts every p_k at 4.0 +- 0.1, which
    caps the entire adaptive mechanism at +-0.2 of exponent no matter what the
    memberships, K(t) or q do -- measured at 0.36% of the output at stage 1.
    Spreading the p_k is what gives the routing something to route.
    """
    if kind == 'default':
        return None
    if kind == 'linspace':
        return [float(v) for v in np.linspace(lo, hi, k)]
    if kind == 'geomspace':
        return [float(v) for v in np.geomspace(lo, hi, k)]
    raise ValueError(f'p_init must be default/linspace/geomspace, got {kind!r}')


def resolve_arm(spec, args):
    """
    Concrete layer configuration for one arm.

    Precedence is preset > --flags > nothing, then an inline [override] on top of
    all of it.  The preset has to win over the flags rather than the other way
    round: a preset only pins the handful of keys that define what that arm IS,
    and those must survive a global flag that was meant for the arms which leave
    the key open.
    """
    name, overrides = parse_arm_spec(spec)
    cfg = dict(ARMS[name])
    cfg['arm'] = spec

    if cfg['kind'] == 'fzooling':
        # p_inits matters just as much here: Fzooling shares the 4.0 +- 0.1
        # default, so a spread-p_k Fzooling is the control that says whether the
        # gain belongs to the spread or to the adaptive routing on top of it.
        fallbacks = dict(num_clusters=args.num_clusters, m=2.0,
                         p_init=args.p_init, p_lo=args.p_lo, p_hi=args.p_hi)
        size_key = 'num_clusters'
    else:
        fallbacks = dict(mask_mode=args.mask_mode, mask_order=args.mask_order,
                         k_min=K_MIN, k_max=K_MAX, q_init=args.q_init,
                         learnable_q=not args.fixed_q,
                         temperature=args.temperature, normalize_input=True,
                         center_init=args.center_init, fzool_type=args.v2_fzool,
                         p_init=args.p_init, p_lo=args.p_lo, p_hi=args.p_hi,
                         pool_mode=args.pool_mode,
                         p_per_channel=args.p_per_channel)
        size_key = 'k_max'

    for key, value in fallbacks.items():
        cfg.setdefault(key, value)
    cfg.update(overrides)
    cfg['p_inits'] = p_init_values(cfg['p_init'], cfg['p_lo'], cfg['p_hi'],
                                   cfg[size_key])
    return cfg


def config_hash(args, arms):
    """Short digest of everything that changes what a run means."""
    payload = {k: v for k, v in sorted(vars(args).items())
               if k not in ('out_prefix', 'save_weights', 'probe_size')}
    payload['resolved_arms'] = {a: resolve_arm(a, args) for a in arms}
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


def prepare_data(dataset, seed):
    x, y = load_dataset(dataset)
    x = x.astype(np.float32) / 255.0
    return get_data_splits(x, y, split=0.6, random_state=seed)[0]


def build_model(cfg, input_shape, num_classes):
    """LeNet-5 mirroring models/lenet5.py with batch_norm=True."""
    def pool():
        if cfg['kind'] == 'fzooling':
            return Fzooling(num_clusters=cfg['num_clusters'],
                            fzool_type=cfg['fzool_type'], m=cfg['m'],
                            p_inits=cfg['p_inits'],
                            pool_size=(2, 2), strides=(2, 2))
        return AdaptiveKFzoolingV2(k_min=cfg['k_min'], k_max=cfg['k_max'],
                                   p_inits=cfg['p_inits'],
                                   fzool_type=cfg['fzool_type'], q_init=cfg['q_init'],
                                   learnable_q=cfg['learnable_q'],
                                   mask_mode=cfg['mask_mode'],
                                   mask_order=cfg['mask_order'],
                                   pool_mode=cfg['pool_mode'],
                                   p_per_channel=cfg['p_per_channel'],
                                   normalize_input=cfg['normalize_input'],
                                   temperature=cfg['temperature'],
                                   pool_size=(2, 2), strides=(2, 2))

    L = tf.keras.layers
    return tf.keras.Sequential([
        L.Resizing(28, 28, input_shape=input_shape),
        L.Conv2D(6, kernel_size=(5, 5), activation='relu'),
        pool(), L.BatchNormalization(),
        L.Conv2D(16, kernel_size=(5, 5), activation='relu'),
        pool(), L.BatchNormalization(),
        L.Flatten(),
        L.Dense(84, activation='relu'),
        L.Dense(num_classes, activation='softmax'),
    ])


def v2_layers(model):
    return [l for l in model.layers if isinstance(l, AdaptiveKFzoolingV2)]


def stage_activations(model, layer, x):
    """Whatever `layer` receives for input `x`, in the layer's own frame."""
    act = tf.keras.Model(model.inputs, layer.input)(x, training=False)
    return layer.normalize(act)


def stage_diagnostics(layer, act):
    """
    The quantities ADAPTIVE_V2_REVIEW.md asks to log, recomputed on a probe batch.

    This mirrors the pre-pooling half of `AdaptiveKFzoolingV2.call` using the
    layer's own helpers, so the mask and the renormalisation cannot drift from
    what training actually used.  p_map is a local inside `call` and is not
    stored on the layer, which is why it has to be recomputed here.
    """
    eps = 1e-6
    q = layer._q()
    u = layer._memberships_q(act, layer.centers, layer.k_max, eps, q)
    h_loc = -tf.reduce_sum(u * tf.math.log(u + eps), axis=-1)

    if layer.mask_mode == 'layer':
        mask = tf.reshape(layer._soft_mask(layer._k_soft(tf.reduce_mean(h_loc))),
                          [1, 1, 1, layer.k_max])
    elif layer.mask_mode == 'location':
        mask = layer._location_mask(layer._k_soft(h_loc), u)
    else:
        mask = None

    u_masked = u if mask is None else layer._normalize_masked_memberships(u, mask, eps)
    p_k = layer.p_min + tf.sigmoid(layer.p_raw) * (layer.p_max - layer.p_min)
    u_pooled = tf.nn.avg_pool2d(u_masked, ksize=layer.pool_size,
                                strides=layer.strides, padding=layer.padding)
    # Via the layer's own router, so this stays correct for maxf and for the
    # per-channel p_raw shape rather than assuming a scalar wavgf exponent.
    p_map = layer._route_p_map(u_pooled, p_k)

    k_loc = layer._k_soft(h_loc).numpy().ravel()
    occupancy = np.bincount(tf.argmax(u, axis=-1).numpy().ravel(),
                            minlength=layer.k_max) / max(k_loc.size, 1)
    p5, p95 = np.percentile(k_loc, [5, 95])
    return {
        'q': float(q.numpy()) if hasattr(q, 'numpy') else float(q),
        'H_mean': float(tf.reduce_mean(h_loc).numpy()),
        'K_mean': float(k_loc.mean()),
        'K_p5': float(p5),
        'K_p95': float(p95),
        'K_spread': float(p95 - p5),
        'temperature': float(layer.temperature.numpy()),
        'p_map_min': float(tf.reduce_min(p_map).numpy()),
        'p_map_max': float(tf.reduce_max(p_map).numpy()),
        'p_map_mean': float(tf.reduce_mean(p_map).numpy()),
        'p_k_std': float(tf.math.reduce_std(p_k).numpy()),
        'occupancy_min': float(occupancy.min()),
        'occupancy_max': float(occupancy.max()),
        'nonfinite_u': float(1.0 - np.isfinite(u.numpy()).mean()),
    }


def location_k_spread(model, x, n=64):
    """p5 / mean / p95 of the per-location K at each V2 stage, after training."""
    out = []
    for l in v2_layers(model):
        d = stage_diagnostics(l, stage_activations(model, l, x[:n]))
        out.append((d['K_p5'], d['K_mean'], d['K_p95']))
    return out


def grad_norms(model, layer, px, py, loss_fn):
    """
    Norm of the loss gradient reaching q, the centers and p_raw.

    The review's leading explanation for V2 being inert is that these gradients
    are too weak to move the routing at all, so they are logged per epoch rather
    than inferred from the end state.  The probe runs with training=False: it
    must not push the BatchNorm moving statistics around behind the real fit.
    """
    watched = {'centers': layer.centers, 'p_raw': layer.p_raw}
    if layer.learnable_q:
        watched['q_raw'] = layer.q_raw
    with tf.GradientTape() as tape:
        loss = loss_fn(py, model(px, training=False))
    grads = tape.gradient(loss, watched)
    out = {}
    for name, g in grads.items():
        out[f'grad_{name}'] = float(tf.norm(g).numpy()) if g is not None else float('nan')
    out.setdefault('grad_q_raw', float('nan'))
    return out


class V2Monitor(tf.keras.callbacks.Callback):
    """Per-epoch H, K(t), q and the review's diagnostics for each V2 stage."""

    def __init__(self, probe=None, loss_fn=None, verbose=True):
        super().__init__()
        self.history = {'h': [], 'k': [], 'q': []}
        self.rows = []
        self.probe = probe
        self.loss_fn = loss_fn
        self.verbose = verbose

    def _lr(self):
        lr = self.model.optimizer.learning_rate
        if isinstance(lr, tf.keras.optimizers.schedules.LearningRateSchedule):
            lr = lr(self.model.optimizer.iterations)
        return float(np.array(lr))

    def on_epoch_end(self, epoch, logs=None):
        layers = v2_layers(self.model)
        if not layers:
            return
        h = [l.current_h_layer() for l in layers]
        k = [l.current_k_soft() for l in layers]
        q = [l.current_q() for l in layers]
        for key, val in (('h', h), ('k', k), ('q', q)):
            self.history[key].append(val)

        base = {'epoch': epoch + 1, 'lr': self._lr()}
        for name, value in (logs or {}).items():
            base[name] = float(value)
        if self.probe is not None:
            px, py = self.probe
            out = self.model(px, training=False).numpy()
            base['nonfinite_out'] = float(1.0 - np.isfinite(out).mean())
            for i, l in enumerate(layers, 1):
                d = stage_diagnostics(l, stage_activations(self.model, l, px))
                d.update(grad_norms(self.model, l, px, py, self.loss_fn))
                base.update({f'{key}_s{i}': v for key, v in d.items()})
        self.rows.append(base)

        if self.verbose:
            print('   ' + ' | '.join(f'S{i}: H={a:.3f} K={b:.2f} q={c:.2f}'
                                     for i, (a, b, c) in enumerate(zip(h, k, q), 1)))


def make_optimizer(args, steps_per_epoch):
    if args.lr_schedule == 'cosine':
        schedule = tf.keras.optimizers.schedules.CosineDecay(
            args.lr, decay_steps=max(args.epochs * steps_per_epoch, 1))
        return tf.keras.optimizers.Adam(learning_rate=schedule)
    return tf.keras.optimizers.Adam(learning_rate=args.lr)


def train_one(arm, data, args, num_classes, seed):
    cfg = resolve_arm(arm, args)
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = data
    # Seeding here, per arm, is what makes the comparison paired: every arm at a
    # given seed starts from the same conv/dense initialisation and the same
    # shuffling order, so the difference between two arms is the pooling layer.
    tf.keras.utils.set_random_seed(seed)

    model = build_model(cfg, x_tr.shape[1:], num_classes)
    loss_fn = tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=args.label_smoothing)
    steps_per_epoch = int(np.ceil(len(x_tr) / args.batch_size))
    model.compile(loss=loss_fn, optimizer=make_optimizer(args, steps_per_epoch),
                  metrics=['accuracy'])

    callbacks = []
    if args.lr_schedule == 'plateau':
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.1, patience=3, cooldown=4,
            min_lr=1e-12, verbose=1))

    monitor = None
    if cfg['kind'] == 'v2':
        model(x_tr[:1], training=False)
        # Centers have to be fitted before the first gradient step, in the same
        # normalised frame the distances are measured in -- otherwise the initial
        # memberships are arbitrary and q has nothing sensible to sharpen.
        initialize_centers_v2(model, x_tr, method=cfg['center_init'],
                              seed=seed, max_samples=128, verbose=False)
        if not args.no_anneal:
            callbacks.append(TemperatureAnnealing(
                t_start=args.temperature, t_end=args.anneal_to,
                epochs=args.epochs, verbose=False))
        probe = None
        if args.probe_size > 0:
            n = min(args.probe_size, len(x_va))
            probe = (tf.convert_to_tensor(x_va[:n]), tf.convert_to_tensor(y_va[:n]))
        monitor = V2Monitor(probe=probe, loss_fn=loss_fn)
        callbacks.append(monitor)

    print(f'\n{"=" * 78}\n> {arm.upper()}  seed={seed}\n{"=" * 78}')
    t0 = time.perf_counter()
    hist = model.fit(x_tr, y_tr, validation_data=(x_va, y_va),
                     epochs=args.epochs, batch_size=args.batch_size,
                     callbacks=callbacks, verbose=2)
    train_s = time.perf_counter() - t0

    spread = location_k_spread(model, x_te) if cfg['kind'] == 'v2' else None
    y_hat = np.argmax(model.predict(x_te, batch_size=args.batch_size, verbose=0), axis=1)
    y_true = np.argmax(y_te, axis=1)

    if args.save_weights:
        safe = re.sub(r'[^0-9A-Za-z_.-]+', '_', arm)
        try:
            model.save_weights(f'{args.out_prefix}_{safe}_s{seed}.weights.h5')
        except Exception as exc:
            print(f'  [warn] could not save weights for {arm}: {exc}')

    result = {
        'arm': arm,
        'seed': seed,
        'acc': accuracy_score(y_true, y_hat) * 100,
        'f1': fbeta_score(y_true, y_hat, beta=1, average='weighted') * 100,
        'best_val_acc': max(hist.history['val_accuracy']) * 100,
        'final_train_acc': hist.history['accuracy'][-1] * 100,
        'train_s': train_s,
        'epochs_run': len(hist.history['accuracy']),
        'monitor': monitor.history if monitor else None,
        'epoch_rows': monitor.rows if monitor else [],
        'loc_spread': spread,
    }

    # Keras keeps the previous graph alive between arms; dropping the model and
    # clearing the session keeps peak GPU memory flat across a multi-seed sweep.
    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return result


def paired_stats(df, baseline, metric='acc'):
    """Per-arm mean/std plus the paired difference against `baseline`."""
    wide = df.pivot(index='seed', columns='arm', values=metric)
    if baseline not in wide.columns:
        return pd.DataFrame()
    rows = []
    for arm in wide.columns:
        d = (wide[arm] - wide[baseline]).dropna().to_numpy(dtype=float)
        n = len(d)
        mean, sd = (float(d.mean()), float(d.std(ddof=1))) if n > 1 else \
                   (float(d.mean()) if n else float('nan'), float('nan'))
        lo = hi = p = float('nan')
        if n > 1 and sd > 0:
            se = sd / np.sqrt(n)
            crit = stats.t.ppf(0.975, n - 1)
            lo, hi = mean - crit * se, mean + crit * se
            p = float(2 * stats.t.sf(abs(mean / se), n - 1))
        rows.append({
            'arm': arm, 'n_seeds': n,
            f'{metric}_mean': round(float(wide[arm].mean()), 3),
            f'{metric}_std': round(float(wide[arm].std(ddof=1)), 3) if n > 1 else float('nan'),
            f'd_{metric}_mean': round(mean, 3),
            f'd_{metric}_std': round(sd, 3),
            'ci95_lo': round(lo, 3), 'ci95_hi': round(hi, 3),
            'p_paired_t': round(p, 4),
        })
    return pd.DataFrame(rows)


def run():
    args = parse_args()
    if args.deterministic:
        # Must happen before any kernel is selected, hence before build/fit.
        tf.config.experimental.enable_op_determinism()
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    cfg_hash = config_hash(args, args.arms)
    tag = f'{args.out_prefix}_{stamp}_{cfg_hash}'
    random.seed(args.seeds[0])
    np.random.seed(args.seeds[0])

    print('\n' + '=' * 78)
    print('MMAX vs MAVG vs ADAPTIVE_K_V2 -- LeNet-5  (paired arms per seed)')
    print(f'lenet5 | {args.dataset} | seeds={args.seeds} | epochs={args.epochs} '
          f'| batch={args.batch_size}')
    print(f'arms={args.arms} | baseline={args.baseline} | lr={args.lr} '
          f'({args.lr_schedule})')
    print(f'K(mmax,mavg)={args.num_clusters} fixed | K(v2) in ['
          f'{K_MIN},{K_MAX}] | q init {args.q_init}'
          f'{" (fixed)" if args.fixed_q else " learnable"} | T={args.temperature}'
          f'{" no-anneal" if args.no_anneal else f" -> {args.anneal_to}"}')
    print(f'GPU: {tf.config.list_physical_devices("GPU")}')
    print(f'run tag: {tag}')
    print('=' * 78)

    results = []
    for seed in args.seeds:
        data = prepare_data(args.dataset, seed)
        (x_tr, _), (x_va, _), (x_te, y_te) = data
        num_classes = y_te.shape[1]
        print(f'\n[seed {seed}] train={len(x_tr)}  val={len(x_va)}  '
              f'test={len(x_te)}  classes={num_classes}')
        for arm in args.arms:
            results.append(train_one(arm, data, args, num_classes, seed))
        del data
        gc.collect()

        # Checkpoint after every seed: a multi-hour sweep has nothing else
        # protecting it from a killed process, and results were only ever
        # written after the whole loop finished, discarding hours of GPU time
        # if the run got cut short.
        partial = pd.DataFrame([{k: v for k, v in r.items()
                                 if k not in ('monitor', 'epoch_rows', 'loc_spread')}
                                for r in results])
        partial.to_csv(f'{tag}_runs.partial.csv', index=False)

    runs = pd.DataFrame([{k: v for k, v in r.items()
                          if k not in ('monitor', 'epoch_rows', 'loc_spread')}
                         for r in results])
    runs['acc'] = runs['acc'].round(3)
    runs['f1'] = runs['f1'].round(3)

    print('\n' + '=' * 78)
    print('RESULTS')
    print('=' * 78)
    print('\n' + runs.to_string(index=False))

    summary = paired_stats(runs, args.baseline)
    if not summary.empty:
        print(f'\nPaired difference in test accuracy vs {args.baseline} '
              f'(pp, {len(args.seeds)} seed(s)):\n')
        print(summary.to_string(index=False))
        if len(args.seeds) < 5:
            print('\n  Fewer than 5 paired seeds: the CI is too wide to rank arms. '
                  'ADAPTIVE_V2_REVIEW.md section 6 asks for at least 5.')
        else:
            print('\n  An arm is only ahead if its CI excludes 0.')

    v2_runs = [r for r in results if r['monitor']]
    if v2_runs:
        print(f'\n{"-" * 78}\nADAPTIVE_K_V2 DETAIL\n{"-" * 78}')
        for r in v2_runs:
            first_q = np.array(r['monitor']['q'][0])
            last_q = np.array(r['monitor']['q'][-1])
            drift = np.abs(last_q - first_q).max()
            print(f'  {r["arm"]} s{r["seed"]}: q {[f"{v:.3f}" for v in first_q]} -> '
                  f'{[f"{v:.3f}" for v in last_q]}  (max drift {drift:.4f}, '
                  f'{"moved" if drift > 0.05 else "essentially frozen"})')
            for i, s in enumerate(r['loc_spread'] or [], 1):
                print(f'      stage {i} K p5/mean/p95: {s[0]:.2f} / {s[1]:.2f} / '
                      f'{s[2]:.2f}   (spread {s[2] - s[0]:.2f} clusters)')
        print('\n  The p95-p5 spread is the number that matters: it says how much the')
        print('  budget really varies across an image. A fixed-K layer would show 0.')

    runs.to_csv(f'{tag}_runs.csv', index=False)
    print(f'\nSaved -> {tag}_runs.csv')
    if not summary.empty:
        summary.to_csv(f'{tag}_paired.csv', index=False)
        print(f'Saved -> {tag}_paired.csv')

    epochs = pd.DataFrame([dict(arm=r['arm'], seed=r['seed'], **row)
                           for r in results for row in r['epoch_rows']])
    if not epochs.empty:
        epochs.to_csv(f'{tag}_epochs.csv', index=False)
        print(f'Saved -> {tag}_epochs.csv')

    with open(f'{tag}_summary.json', 'w') as f:
        json.dump({
            'model': 'lenet5', 'dataset': args.dataset, 'run_tag': tag,
            'config_hash': cfg_hash, 'args': vars(args),
            'resolved_arms': {a: resolve_arm(a, args) for a in args.arms},
            'k_range_v2': [K_MIN, K_MAX],
            'runs': [{k: v for k, v in r.items() if k != 'epoch_rows'}
                     for r in results],
            'paired': summary.to_dict(orient='records') if not summary.empty else [],
        }, f, indent=2, default=float)
    print(f'Saved -> {tag}_summary.json\n')
    return runs


if __name__ == '__main__':
    run()
