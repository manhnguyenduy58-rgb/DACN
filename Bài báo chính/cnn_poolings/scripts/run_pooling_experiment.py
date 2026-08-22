"""
The paired sweep runner (PROMPT.md sections 1a, 1b, 5; DFKM_POOLING_PLAN.md §0).

Replaces run_three_pooling_v2{,_lenet5}.py, which could not be used as they
stood: they import `adaptive_k_v2`, which was deleted with the rest of that
extension, they merge the official test set into the training pool, and they draw
a new split per seed.  What survives from them is the design that worked -- arm
presets with inline overrides, one seed loop inside one process, a checkpoint CSV
after every run, paired statistics against a named baseline.

Three things this runner enforces in code rather than by discipline:

  1. `--split-mode official` (the default) locks the publisher's test set and
     carves train/val from the train pool with a FIXED random_state, so every arm
     at every seed sees the same partition.  `split_id` goes into every row.
  2. In `--mode screening` the test set is dropped immediately after loading.
     Not "not printed" -- deleted, so no code path can evaluate it.  Search runs
     may only see validation (section 5b).
  3. Seeds are range-checked: screening draws from 100..119, confirmation from
     200..219, and confirmation refuses seeds already used for screening.

Examples

  # noise floor / baselines, screening
  python -m cnn_poolings.scripts.run_pooling_experiment \
      --backbone mini_alexnet --dataset imagenette \
      --arms mavg mmax --seeds 100 101 102 103 104

  # the m sweep of DFKM_POOLING_PLAN.md 1.2 (V3 of section 1)
  python -m cnn_poolings.scripts.run_pooling_experiment --backbone lenet5 \
      --dataset cifar10 --seeds 100 101 102 103 104 \
      --arms 'mavg[m=1.1]' 'mavg[m=1.25]' 'mavg[m=1.5]' mavg 'mavg[m=3.0]' 'mavg[m=5.0]'

  # the exponent ceiling of 1.1
  python -m cnn_poolings.scripts.run_pooling_experiment --backbone lenet5 \
      --dataset cifar10 --seeds 100 101 102 103 104 \
      --arms mavg oracle_global oracle_conv
"""
import argparse
import csv
import gc
import hashlib
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats
from sklearn.metrics import accuracy_score, fbeta_score

from ..data_splits import prepare_splits
from ..flops import describe
from ..models import create_lenet5, create_mini_alexnet
from ..pooling_layers import (ConvPooling2D, DFKMPooling, Fzooling,
                              OracleLpPooling2D, SEAvgPooling2D)
from ..training import is_converged_run

SCREEN_SEEDS = range(100, 120)          # section 5a
CONFIRM_SEEDS = range(200, 220)

# An arm is one pooling configuration.  A preset pins the keys that define what
# the arm IS; everything else falls back to the flags, and an inline [override]
# beats both -- e.g. mavg[m=1.25].
ARMS = {
    # the paper's two operators, Eq. 6 and Eq. 7
    'mavg':          {'kind': 'fzooling', 'fzool_type': 'wavgf'},
    'mmax':          {'kind': 'fzooling', 'fzool_type': 'maxf'},
    # fixed-exponent Lp: K=1 makes u degenerate, so p_map is exactly p
    'lp':            {'kind': 'fzooling', 'fzool_type': 'wavgf', 'num_clusters': 1,
                      'p_inits': [2.0]},
    # the exponent-channel ceiling (plan 1.1)
    'oracle_global': {'kind': 'oracle', 'router': 'global'},
    'oracle_conv':   {'kind': 'oracle', 'router': 'conv'},
    # DFKM memberships (plan §7)
    'dfkm':          {'kind': 'dfkm', 'membership_mode': 'entropy', 'scale_norm': 'mean'},
    'dfkm_raw':      {'kind': 'dfkm', 'membership_mode': 'entropy', 'scale_norm': 'none'},
    'dfkm_fcm':      {'kind': 'dfkm', 'membership_mode': 'fcm'},
    'dfkm_frozen':   {'kind': 'dfkm', 'membership_mode': 'entropy', 'scale_norm': 'mean',
                      'lambda_learnable': False},
    # DFKM's adaptive loss, the half of the paper ported last.  With 'dfkm'
    # (entropy, plain) and 'mavg' (fcm, plain) these close a 2x2: fuzzifier axis
    # (m vs lambda) crossed with distance axis (squared vs phi_delta).  Both nest
    # their own baseline exactly at delta -> inf, so a paired difference isolates
    # delta.  Sweep it with [delta=...].
    #
    # Registered before running, then measured (MECHANISMS.md section A): the
    # outlier robustness these are for is already supplied -- more completely --
    # by scale_norm='mean', and delta's remaining reach over membership sharpness
    # is 150x narrower than m's and sits inside the range G1.2 swept flat.  Kept
    # runnable because the 2x2 is what makes that statement checkable, not because
    # a sweep is expected to move accuracy.
    'adaptive':      {'kind': 'dfkm', 'membership_mode': 'fcm',
                      'distance_mode': 'adaptive'},
    'dfkm_adaptive': {'kind': 'dfkm', 'membership_mode': 'entropy',
                      'scale_norm': 'mean', 'distance_mode': 'adaptive'},
    # section 4b controls: no FCM at all
    'ctrl_se':       {'kind': 'se'},
    'ctrl_conv':     {'kind': 'conv', 'depthwise': False},
    'ctrl_dwconv':   {'kind': 'conv', 'depthwise': True},
    'avg':           {'kind': 'keras', 'op': 'avg'},
    'max':           {'kind': 'keras', 'op': 'max'},
}

ARM_KEYS = {
    'm': float, 'num_clusters': int, 'fzool_type': str, 'p': float,
    'p_lo': float, 'p_hi': float, 'p_init': str,
    'membership_mode': str, 'scale_norm': str, 'lambda_init': float,
    'distance_mode': str, 'delta': float,
    'lambda_learnable': lambda v: str(v).lower() not in ('0', 'false', 'no'),
    'aux_loss_weight': float, 'router': str,
    'per_channel': lambda v: str(v).lower() not in ('0', 'false', 'no'),
    'output_mode': str, 'routing': str, 'reduction': int,
    'affine_per_channel': lambda v: str(v).lower() not in ('0', 'false', 'no'),
    'depthwise': lambda v: str(v).lower() not in ('0', 'false', 'no'),
}

for _gpu in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass


# ----------------------------------------------------------------------
# arms
# ----------------------------------------------------------------------
def parse_arm_spec(spec):
    """'mavg[m=1.25]' -> ('mavg', {'m': 1.25})."""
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
                raise ValueError(f'unknown key {key!r} in {spec!r}; allowed: '
                                 f'{sorted(ARM_KEYS)}')
            overrides[key] = ARM_KEYS[key](value.strip())
    return name, overrides


def p_init_values(kind, lo, hi, k):
    if kind == 'default':
        return None
    if kind == 'linspace':
        return [float(v) for v in np.linspace(lo, hi, k)]
    if kind == 'geomspace':
        return [float(v) for v in np.geomspace(lo, hi, k)]
    raise ValueError(f'p_init must be default/linspace/geomspace, got {kind!r}')


def resolve_arm(spec, args):
    name, overrides = parse_arm_spec(spec)
    cfg = dict(ARMS[name])
    cfg['arm'] = spec
    cfg.setdefault('num_clusters', args.num_clusters)
    cfg.setdefault('m', args.m)
    cfg.update(overrides)

    if 'p' in cfg:                      # fixed exponent: every cluster the same
        cfg['p_inits'] = [float(cfg['p'])] * cfg['num_clusters']
    elif 'p_inits' not in cfg:
        cfg['p_inits'] = p_init_values(args.p_init, args.p_lo, args.p_hi,
                                       cfg['num_clusters'])
    return cfg


def make_pool_factory(cfg):
    def factory():
        if cfg['kind'] == 'fzooling':
            return Fzooling(num_clusters=cfg['num_clusters'],
                            fzool_type=cfg['fzool_type'], m=cfg['m'],
                            p_inits=cfg['p_inits'], pool_size=(2, 2), strides=(2, 2))
        if cfg['kind'] == 'oracle':
            return OracleLpPooling2D(router=cfg['router'], pool_size=(2, 2),
                                     strides=(2, 2),
                                     per_channel=cfg.get('per_channel', False))
        if cfg['kind'] == 'dfkm':
            return DFKMPooling(
                num_clusters=cfg['num_clusters'], pool_size=(2, 2), strides=(2, 2),
                p_inits=cfg['p_inits'], fzool_type=cfg.get('fzool_type', 'wavgf'),
                membership_mode=cfg['membership_mode'], m=cfg['m'],
                distance_mode=cfg.get('distance_mode', 'plain'),
                delta=cfg.get('delta', 1.0),
                scale_norm=cfg.get('scale_norm', 'mean'),
                lambda_init=cfg.get('lambda_init'),
                lambda_learnable=cfg.get('lambda_learnable', True),
                aux_loss_weight=cfg.get('aux_loss_weight', 0.0),
                output_mode=cfg.get('output_mode', 'exponent'),
                routing=cfg.get('routing', 'learned'),
                affine_per_channel=cfg.get('affine_per_channel', True))
        if cfg['kind'] == 'se':
            return SEAvgPooling2D(pool_size=(2, 2), strides=(2, 2),
                                  reduction=cfg.get('reduction', 16))
        if cfg['kind'] == 'conv':
            return ConvPooling2D(pool_size=(2, 2), strides=(2, 2),
                                 depthwise=cfg.get('depthwise', False))
        if cfg['kind'] == 'keras':
            L = tf.keras.layers
            op = L.AveragePooling2D if cfg['op'] == 'avg' else L.MaxPooling2D
            return op(pool_size=(2, 2), strides=(2, 2))
        raise ValueError(cfg['kind'])
    return factory


def build_model(cfg, backbone, input_shape, num_classes):
    builder = create_lenet5 if backbone == 'lenet5' else create_mini_alexnet
    # batch_norm=True and one pooling instance per stage: PROMPT.md section 1a.
    return builder(input_shape=input_shape, num_classes=num_classes,
                   batch_norm=True, pool_factory=make_pool_factory(cfg))


# ----------------------------------------------------------------------
# monitoring
# ----------------------------------------------------------------------
class PoolMonitor(tf.keras.callbacks.Callback):
    """
    Per-epoch state of whatever the pooling layers are learning.

    lambda is logged for the same reason p_k always was: an arm whose lambda never
    moves is a fixed-temperature arm wearing a learnable label, and section 8.3
    treats ||grad lambda_raw|| ~ 0 as a stop condition.
    """

    def __init__(self):
        super().__init__()
        self.rows = []

    def _lr(self):
        lr = self.model.optimizer.learning_rate
        if isinstance(lr, tf.keras.optimizers.schedules.LearningRateSchedule):
            lr = lr(self.model.optimizer.iterations)
        return float(np.array(lr))

    def on_epoch_end(self, epoch, logs=None):
        row = {'epoch': epoch + 1, 'lr': self._lr()}
        for name, value in (logs or {}).items():
            row[name] = float(value)
        stage = 0
        for layer in self.model.layers:
            if isinstance(layer, (Fzooling, DFKMPooling, OracleLpPooling2D)):
                stage += 1
                if hasattr(layer, 'p_raw'):
                    p_k = (layer.p_min + tf.sigmoid(layer.p_raw)
                           * (layer.p_max - layer.p_min)).numpy()
                    row[f'p_mean_s{stage}'] = float(np.mean(p_k))
                    row[f'p_std_s{stage}'] = float(np.std(p_k))
                if isinstance(layer, DFKMPooling):
                    row[f'lambda_s{stage}'] = layer.current_lambda()
                if isinstance(layer, OracleLpPooling2D):
                    row[f'p_mean_s{stage}'] = layer.current_p()
        self.rows.append(row)


def make_optimizer(args, steps_per_epoch):
    if args.lr_schedule == 'cosine':
        schedule = tf.keras.optimizers.schedules.CosineDecay(
            args.lr, decay_steps=max(args.epochs * steps_per_epoch, 1))
        return tf.keras.optimizers.Adam(learning_rate=schedule)
    return tf.keras.optimizers.Adam(learning_rate=args.lr)


# ----------------------------------------------------------------------
# one run
# ----------------------------------------------------------------------
def train_one(spec, data, args, num_classes, seed, repeat, split_hash, cfg_hash):
    cfg = resolve_arm(spec, args)
    (x_tr, y_tr), (x_va, y_va), test = data

    # Per-arm seeding is what makes the comparison paired: same conv/dense init,
    # same shuffling order, so the difference between arms is the pooling layer.
    # `repeat` perturbs nothing -- re-running the same seed is how sigma_nondet
    # gets measured (PROMPT.md section 2).
    tf.keras.utils.set_random_seed(seed)

    model = build_model(cfg, args.backbone, x_tr.shape[1:], num_classes)
    model(x_tr[:1], training=False)

    # DFKM with scale_norm='none' needs its temperature put on the scale of the
    # real distances before the first step, or the memberships start saturated.
    for layer in model.layers:
        if isinstance(layer, DFKMPooling) and layer.scale_norm == 'none' \
                and cfg.get('lambda_init') is None:
            act = tf.keras.Model(model.inputs, layer.input)(x_tr[:64], training=False)
            layer.calibrate_lambda(act)

    cost = describe(model)
    loss_fn = tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=args.label_smoothing)
    steps = int(np.ceil(len(x_tr) / args.batch_size))
    model.compile(loss=loss_fn, optimizer=make_optimizer(args, steps),
                  metrics=['accuracy'])

    callbacks = [PoolMonitor()]
    if args.lr_schedule == 'plateau':
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.1, patience=3, cooldown=4,
            min_lr=1e-12, verbose=0))
    if args.early_stop_patience > 0:
        # On validation only.  Early stopping on test would be the same leak the
        # split fix exists to close.
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=args.early_stop_patience,
            restore_best_weights=True, verbose=0))

    print(f'\n{"=" * 78}\n> {spec}  seed={seed} rep={repeat}  '
          f'({cost["n_params"]:,} params, {cost["flops"]:,} FLOPs)\n{"=" * 78}')
    t0 = time.perf_counter()
    hist = model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=args.epochs,
                     batch_size=args.batch_size, callbacks=callbacks, verbose=2)
    train_s = time.perf_counter() - t0

    val_pred = np.argmax(model.predict(x_va, batch_size=args.batch_size, verbose=0), axis=1)
    val_true = np.argmax(y_va, axis=1)
    row = {
        'dataset': args.dataset, 'backbone': args.backbone, 'arm': spec,
        'seed': seed, 'repeat': repeat, 'split_id': split_hash,
        'config_hash': cfg_hash, 'mode': args.mode,
        'n_params': cost['n_params'], 'n_params_trainable': cost['n_params_trainable'],
        'flops': cost['flops'],
        'val_acc': accuracy_score(val_true, val_pred) * 100,
        'val_f1': fbeta_score(val_true, val_pred, beta=1, average='weighted') * 100,
        'best_val_acc': max(hist.history['val_accuracy']) * 100,
        'best_epoch': int(np.argmin(hist.history['val_loss']) + 1),
        'final_train_acc': hist.history['accuracy'][-1] * 100,
        'epochs_run': len(hist.history['accuracy']),
        'converged': bool(is_converged_run({'history': hist.history}, num_classes)),
        'train_s': round(train_s, 1),
        'test_acc': float('nan'), 'test_f1': float('nan'),
    }

    if args.mode == 'confirmation':
        (x_te, y_te) = test
        te_pred = np.argmax(model.predict(x_te, batch_size=args.batch_size, verbose=0), axis=1)
        te_true = np.argmax(y_te, axis=1)
        row['test_acc'] = accuracy_score(te_true, te_pred) * 100
        row['test_f1'] = fbeta_score(te_true, te_pred, beta=1, average='weighted') * 100
        row['train_test_gap'] = row['final_train_acc'] - row['test_acc']
        # McNemar (section 5c) needs the predictions themselves, not a summary.
        np.save(f'{args.out_prefix}_preds_{_safe(spec)}_s{seed}r{repeat}.npy', te_pred)

    epochs = [dict(arm=spec, seed=seed, repeat=repeat, **r) for r in callbacks[0].rows]

    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return row, epochs


def _safe(s):
    return ''.join(c if c.isalnum() or c in '._-' else '_' for c in s)


# ----------------------------------------------------------------------
# stats
# ----------------------------------------------------------------------
def paired_stats(df, baseline, metric):
    """Per-arm mean/std plus the paired difference against `baseline`."""
    frame = df[df['repeat'] == 0] if 'repeat' in df else df
    wide = frame.pivot_table(index='seed', columns='arm', values=metric)
    if baseline not in wide.columns:
        return pd.DataFrame()
    rows = []
    for arm in wide.columns:
        d = (wide[arm] - wide[baseline]).dropna().to_numpy(dtype=float)
        n = len(d)
        mean = float(d.mean()) if n else float('nan')
        sd = float(d.std(ddof=1)) if n > 1 else float('nan')
        lo = hi = p = wilcoxon = float('nan')
        if n > 1 and sd > 0:
            se = sd / np.sqrt(n)
            crit = stats.t.ppf(0.975, n - 1)
            lo, hi = mean - crit * se, mean + crit * se
            p = float(2 * stats.t.sf(abs(mean / se), n - 1))
            if arm != baseline:
                try:
                    wilcoxon = float(stats.wilcoxon(d).pvalue)
                except ValueError:
                    pass
        rows.append({
            'arm': arm, 'n_seeds': n,
            f'{metric}_mean': round(float(wide[arm].mean()), 3),
            f'{metric}_std': round(float(wide[arm].std(ddof=1)), 3) if n > 1 else float('nan'),
            'd_mean': round(mean, 3), 'd_std': round(sd, 3),
            'ci95_lo': round(lo, 3), 'ci95_hi': round(hi, 3),
            'p_paired_t': round(p, 4), 'p_wilcoxon': round(wilcoxon, 4),
            'wins': int((d > 0).sum()),
        })
    return pd.DataFrame(rows)


def divergence_table(df, baseline=None):
    """
    Divergence rate per arm with a Clopper-Pearson interval (plan section 3.2).

    A proportion, so it gets a binomial interval and Fisher's exact test against
    the baseline -- not a t-test, which assumes a continuous outcome.  This is the
    one endpoint in the plan that the exponent ceiling does not block, because
    divergence is a numerical event rather than an effect of p.

    Note what a rate of 0 everywhere would mean here: not that the instability the
    paper reported is imaginary, but that this codebase already removed it.  The
    memberships are evaluated as softmax(-q log d) and the Lp pool in the log
    domain, and both rewrites exist precisely because the direct forms overflowed.
    """
    rows = []
    base = None
    if baseline is not None and baseline in set(df['arm']):
        g = df[df['arm'] == baseline]
        base = (int((~g['converged']).sum()), int((g['converged']).sum()))
    for arm, g in df.groupby('arm'):
        n, k = len(g), int((~g['converged']).sum())
        lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
        hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
        row = {'arm': arm, 'runs': n, 'diverged': k,
               'rate': round(k / n, 4), 'ci95_lo': round(float(lo), 4),
               'ci95_hi': round(float(hi), 4), 'p_fisher': float('nan')}
        if base is not None and arm != baseline:
            row['p_fisher'] = round(float(stats.fisher_exact(
                [[k, n - k], [base[0], base[1]]]).pvalue), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def config_hash(args, arms):
    payload = {k: v for k, v in sorted(vars(args).items())
               if k not in ('out_prefix', 'seeds', 'repeats')}
    payload['resolved_arms'] = {a: resolve_arm(a, args) for a in arms}
    return hashlib.sha1(json.dumps(payload, sort_keys=True,
                                   default=str).encode()).hexdigest()[:8]


def append_csv(path, row):
    """Incremental, never overwriting: a multi-hour sweep must survive a kill."""
    exists = os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


# ----------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backbone', choices=('lenet5', 'mini_alexnet'),
                    default='mini_alexnet')
    ap.add_argument('--dataset', default='imagenette')
    ap.add_argument('--split-mode', choices=('official', 'legacy'), default='official')
    ap.add_argument('--mode', choices=('screening', 'confirmation'), default='screening',
                    help="'screening' deletes the test set after loading, so no "
                         'code path can look at it (section 5b)')
    ap.add_argument('--arms', nargs='+', default=['mavg', 'mmax'])
    ap.add_argument('--baseline', default='mavg')
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(100, 105)))
    ap.add_argument('--repeats', type=int, default=1,
                    help='re-runs of every (arm, seed) pair.  >1 measures '
                         'sigma_nondet, the GPU non-determinism floor')
    ap.add_argument('--allow-any-seeds', action='store_true',
                    help='bypass the 100..119 / 200..219 seed protocol; only for '
                         'reproducing pre-protocol numbers')

    ap.add_argument('--num-clusters', type=int, default=10)
    ap.add_argument('--m', type=float, default=2.0)
    ap.add_argument('--p-init', choices=('default', 'linspace', 'geomspace'),
                    default='default')
    ap.add_argument('--p-lo', type=float, default=1.0)
    ap.add_argument('--p-hi', type=float, default=4.0)

    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--lr-schedule', choices=('fixed', 'cosine', 'plateau'),
                    default='fixed',
                    help="'fixed' gives every arm the same optimisation budget; "
                         'plateau hands different arms different budgets and was '
                         'what dirtied the v2 comparison')
    ap.add_argument('--early-stop-patience', type=int, default=0,
                    help='0 disables.  On val_loss only')
    ap.add_argument('--label-smoothing', type=float, default=0.25)
    ap.add_argument('--deterministic', action='store_true')
    ap.add_argument('--data-fraction', type=float, default=1.0,
                    help='keep only this fraction of train/val.  Smoke tests and '
                         'wiring checks only -- it changes what the numbers mean, '
                         'so it is recorded in the config hash and in every row')

    ap.add_argument('--out-prefix', default=None)
    return ap.parse_args()


def check_seeds(args):
    if args.allow_any_seeds:
        print('  [warn] --allow-any-seeds: this run is outside the seed protocol')
        return
    allowed = SCREEN_SEEDS if args.mode == 'screening' else CONFIRM_SEEDS
    bad = [s for s in args.seeds if s not in allowed]
    if bad:
        raise SystemExit(
            f'seeds {bad} are not {args.mode} seeds ({allowed.start}..{allowed.stop - 1}).\n'
            'Section 5a keeps the two pools apart so the confirmation run is not '
            "measuring the winner's curse from the search.")


def run():
    args = parse_args()
    check_seeds(args)
    if args.deterministic:
        tf.config.experimental.enable_op_determinism()

    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    cfg_hash = config_hash(args, args.arms)
    if args.out_prefix is None:
        args.out_prefix = f'{args.backbone}_{args.dataset}_{args.mode}'
    tag = f'{args.out_prefix}_{stamp}_{cfg_hash}'

    (train, val, test), split_hash = prepare_splits(args.dataset,
                                                    split_mode=args.split_mode)
    if args.mode == 'screening':
        test = None                    # section 5b, enforced by deletion
        gc.collect()

    if args.data_fraction < 1.0:
        cut = lambda a, n: (a[0][:n], a[1][:n])
        train = cut(train, max(int(len(train[0]) * args.data_fraction), 1))
        val = cut(val, max(int(len(val[0]) * args.data_fraction), 1))
        print(f'  [warn] --data-fraction {args.data_fraction}: smoke-test sizes, '
              f'not a reportable measurement')

    num_classes = train[1].shape[1]
    print('\n' + '=' * 78)
    print(f'{args.backbone} | {args.dataset} | split={args.split_mode} '
          f'({split_hash}) | mode={args.mode}')
    print(f'arms={args.arms} | baseline={args.baseline} | seeds={args.seeds} '
          f'| repeats={args.repeats}')
    print(f'train={len(train[0])} val={len(val[0])} '
          f'test={"LOCKED" if test is None else len(test[0])} classes={num_classes}')
    print(f'epochs={args.epochs} batch={args.batch_size} lr={args.lr} '
          f'({args.lr_schedule}) | GPU: {tf.config.list_physical_devices("GPU")}')
    print(f'run tag: {tag}')
    print('=' * 78)

    runs_path, epochs_path = f'{tag}_runs.csv', f'{tag}_epochs.csv'
    rows, epoch_rows = [], []
    for repeat in range(args.repeats):
        for seed in args.seeds:
            for spec in args.arms:
                row, ep = train_one(spec, (train, val, test), args, num_classes,
                                    seed, repeat, split_hash, cfg_hash)
                rows.append(row)
                epoch_rows.extend(ep)
                append_csv(runs_path, row)          # after every run, not at the end
                pd.DataFrame(epoch_rows).to_csv(epochs_path, index=False)

    runs = pd.DataFrame(rows)
    print('\n' + '=' * 78 + '\nRESULTS\n' + '=' * 78)
    metric = 'val_acc' if args.mode == 'screening' else 'test_acc'
    cols = ['arm', 'seed', 'repeat', 'val_acc', 'best_val_acc', 'final_train_acc',
            'converged', 'epochs_run', 'best_epoch', 'train_s', 'n_params', 'flops']
    if args.mode == 'confirmation':
        cols.insert(4, 'test_acc')
    print('\n' + runs[cols].to_string(index=False))

    summary = paired_stats(runs, args.baseline, metric)
    if not summary.empty:
        print(f'\nPaired difference in {metric} vs {args.baseline} (pp):\n')
        print(summary.to_string(index=False))
        print('\n  An arm is only ahead if its CI excludes 0.')
        summary.to_csv(f'{tag}_paired.csv', index=False)

    div = divergence_table(runs, args.baseline)
    print(f'\nDivergence rate (Clopper-Pearson 95%, Fisher exact vs {args.baseline}):\n')
    print(div.to_string(index=False))
    div.to_csv(f'{tag}_divergence.csv', index=False)

    if args.repeats > 1:
        # sigma_nondet: the same arm at the same seed, re-run.
        spread = runs.groupby(['arm', 'seed'])[metric].std(ddof=1).dropna()
        if len(spread):
            print(f'\nsigma_nondet (same arm, same seed, {args.repeats} repeats): '
                  f'mean {spread.mean():.3f} pp, max {spread.max():.3f} pp')

    with open(f'{tag}_summary.json', 'w') as f:
        json.dump({'tag': tag, 'args': vars(args), 'split_id': split_hash,
                   'config_hash': cfg_hash,
                   'resolved_arms': {a: resolve_arm(a, args) for a in args.arms},
                   'runs': rows,
                   'paired': summary.to_dict('records') if not summary.empty else [],
                   'divergence': div.to_dict('records')},
                  f, indent=2, default=float)
    print(f'\nSaved -> {runs_path}, {epochs_path}, {tag}_summary.json\n')
    return runs


if __name__ == '__main__':
    run()
