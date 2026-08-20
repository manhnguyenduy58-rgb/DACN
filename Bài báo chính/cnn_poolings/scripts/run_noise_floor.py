"""
The noise floor (PROMPT.md section 2, DFKM_POOLING_PLAN.md 0.3).

Three quantities that get confused with each other, measured separately here
because every later claim is denominated in them:

  sigma_nondet   same arm, same seed, re-run N times.  Pure GPU non-determinism
                 (cuDNN autotuning, atomic accumulation).  Measured at 0.72 pp on
                 LeNet-5/CIFAR-10 -- if it is anywhere near that again, it alone
                 contributes sqrt(2)*sigma to every paired difference.
  sigma_seed     same arm, different seeds.  Initialisation and shuffling.
  sigma_paired   the difference (armA - armB) at matched seed and split.  THIS is
                 the quantity power analysis and confidence intervals run on.

sigma_paired must NOT be derived from the binomial formula sqrt(p(1-p)/n): that is
the standard error of ONE arm's accuracy.  Two models scored on the same test set
have Var(d) = Var(A) + Var(B) - 2Cov(A,B) with a large covariance, so the honest
quantity is McNemar-flavoured -- SE ~ sqrt(b+c)/n over the images where the two
models disagree.  This script reports the seed-level SD, which already contains
the covariance, and the run plan should quote that.

Schedule (16 runs by default, ~3 GPU-h on Mini-AlexNet/Imagenette at 50 epochs):
    2 arms x 5 seeds            -> sigma_seed, sigma_paired
    2 arms x 1 seed x 3 repeats -> sigma_nondet

    python -m cnn_poolings.scripts.run_noise_floor \
        --backbone mini_alexnet --dataset imagenette --epochs 50
"""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd

from ..data_splits import prepare_splits
from .run_pooling_experiment import (append_csv, config_hash, resolve_arm,
                                     train_one)


def power_table(sigma, deltas=(0.5, 1.0, 1.5, 2.0, 3.0, 5.0)):
    """
    n ~ 7.85 (sigma/Delta)^2 -- paired t, alpha=0.05 two-sided, power 0.80.

    The constant is (z_{0.975} + z_{0.80})^2 = (1.96 + 0.84)^2; the t correction
    adds roughly one seed at these sizes, which the ceil() below absorbs.
    """
    return pd.DataFrame([{'delta_pp': d,
                          'n_seeds': int(np.ceil(7.85 * (sigma / d) ** 2))}
                         for d in deltas])


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backbone', choices=('lenet5', 'mini_alexnet'),
                    default='mini_alexnet')
    ap.add_argument('--dataset', default='imagenette')
    ap.add_argument('--split-mode', choices=('official', 'legacy'), default='official')
    ap.add_argument('--arms', nargs='+', default=['mavg', 'mmax'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[100, 101, 102, 103, 104])
    ap.add_argument('--repeat-seed', type=int, default=100)
    ap.add_argument('--repeat-n', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--lr-schedule', choices=('fixed', 'cosine', 'plateau'),
                    default='fixed')
    ap.add_argument('--label-smoothing', type=float, default=0.25)
    ap.add_argument('--num-clusters', type=int, default=10)
    ap.add_argument('--m', type=float, default=2.0)
    ap.add_argument('--p-init', choices=('default', 'linspace', 'geomspace'),
                    default='default')
    ap.add_argument('--p-lo', type=float, default=1.0)
    ap.add_argument('--p-hi', type=float, default=4.0)
    ap.add_argument('--early-stop-patience', type=int, default=0)
    ap.add_argument('--data-fraction', type=float, default=1.0)
    ap.add_argument('--deterministic', action='store_true')
    ap.add_argument('--out-prefix', default=None)
    args = ap.parse_args()
    # train_one() reads these off the namespace; the noise-floor run is always a
    # screening run, so the test set never gets loaded.
    args.mode = 'screening'
    args.baseline = args.arms[0]
    return args


def run():
    args = parse_args()
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    cfg_hash = config_hash(args, args.arms)
    prefix = args.out_prefix or f'noisefloor_{args.backbone}_{args.dataset}'
    tag = f'{prefix}_{stamp}_{cfg_hash}'
    runs_path = f'{tag}_runs.csv'

    (train, val, _), split_hash = prepare_splits(args.dataset, split_mode=args.split_mode)
    if args.data_fraction < 1.0:
        cut = lambda a, n: (a[0][:n], a[1][:n])
        train = cut(train, max(int(len(train[0]) * args.data_fraction), 1))
        val = cut(val, max(int(len(val[0]) * args.data_fraction), 1))
    num_classes = train[1].shape[1]

    schedule = [(seed, 0) for seed in args.seeds]
    schedule += [(args.repeat_seed, r) for r in range(1, args.repeat_n)]

    print('=' * 78)
    print(f'NOISE FLOOR | {args.backbone} | {args.dataset} | split {split_hash}')
    print(f'arms={args.arms} seeds={args.seeds} '
          f'repeats of seed {args.repeat_seed}: {args.repeat_n}')
    print(f'train={len(train[0])} val={len(val[0])} test=LOCKED (screening mode)')
    print(f'{len(schedule) * len(args.arms)} runs, {args.epochs} epochs each')
    print('=' * 78)

    # The per-epoch history is written too: these runs go the full epoch budget,
    # so they are also the measurement the epoch-cut ablation needs (section 0.4).
    # analyse_epoch_cut reads this file; no extra GPU time is spent on it.
    epochs_path = f'{tag}_epochs.csv'
    rows, epoch_rows = [], []
    for seed, repeat in schedule:
        for arm in args.arms:
            row, ep = train_one(arm, (train, val, None), args, num_classes,
                                seed, repeat, split_hash, cfg_hash)
            rows.append(row)
            epoch_rows.extend(ep)
            append_csv(runs_path, row)
            pd.DataFrame(epoch_rows).to_csv(epochs_path, index=False)

    df = pd.DataFrame(rows)
    metric = 'val_acc'

    # sigma_nondet: spread over repeats of one seed
    rep = df[df['seed'] == args.repeat_seed]
    nondet = rep.groupby('arm')[metric].agg(['mean', 'std', 'min', 'max', 'count'])
    nondet['range'] = nondet['max'] - nondet['min']

    # sigma_seed: spread over seeds, first repeat only
    first = df[df['repeat'] == 0]
    per_seed = first.groupby('arm')[metric].agg(['mean', 'std', 'count'])

    # sigma_paired: the arm-to-arm difference at matched seed
    wide = first.pivot_table(index='seed', columns='arm', values=metric)
    base = args.arms[0]
    paired = {}
    for arm in args.arms[1:]:
        d = (wide[arm] - wide[base]).dropna()
        paired[f'{arm}-{base}'] = {'mean': float(d.mean()),
                                   'sd': float(d.std(ddof=1)),
                                   'n': int(len(d))}

    print('\n' + '=' * 78 + '\nNOISE FLOOR\n' + '=' * 78)
    print(f'\nsigma_nondet (seed {args.repeat_seed}, {args.repeat_n} repeats):\n')
    print(nondet.round(3).to_string())
    print('\nsigma_seed (repeat 0):\n')
    print(per_seed.round(3).to_string())
    print('\nsigma_paired:\n')
    for key, v in paired.items():
        print(f'  {key}: mean {v["mean"]:+.3f} pp, SD {v["sd"]:.3f} pp, n={v["n"]}')

    sigma_paired = max((v['sd'] for v in paired.values()), default=float('nan'))
    if np.isfinite(sigma_paired):
        print(f'\nPower analysis at sigma_paired = {sigma_paired:.3f} pp:\n')
        print(power_table(sigma_paired).to_string(index=False))
        print('\n  Pick n from the Delta you actually intend to detect and record '
              'that choice BEFORE the search sweep (section 2).')

    worst_nondet = float(nondet['std'].max())
    if worst_nondet > 0.3:
        print(f'\n  [!] sigma_nondet {worst_nondet:.3f} pp > 0.3 pp: PROMPT.md '
              'section 2 says enable op determinism (--deterministic) before '
              'trusting any paired comparison, or raise n to absorb it.')

    with open(f'{tag}_noise_floor.json', 'w') as f:
        json.dump({'tag': tag, 'split_id': split_hash, 'args': vars(args),
                   'sigma_nondet': nondet.round(4).to_dict(),
                   'sigma_seed': per_seed.round(4).to_dict(),
                   'sigma_paired': paired,
                   'power': power_table(sigma_paired).to_dict('records')
                   if np.isfinite(sigma_paired) else []},
                  f, indent=2, default=float)
    print(f'\nSaved -> {runs_path}, {epochs_path}, {tag}_noise_floor.json')
    print(f'Next: python -m cnn_poolings.scripts.analyse_epoch_cut {epochs_path}\n')


if __name__ == '__main__':
    run()
