"""
Where to cut the epoch budget (PROMPT.md section 6.2, DFKM_POOLING_PLAN.md 0.4).

Section 0e of PROMPT.md measured every logged quantity frozen to four decimals
from epoch 37 of 50 -- the LR had bottomed out under ReduceLROnPlateau and 28% of
the compute changed nothing.  That ablation multiplies into every experiment
afterwards, so it is worth doing before the sweeps rather than after.

Reads the `*_epochs.csv` a runner writes and reports, per arm and overall, the
first epoch at which val_loss is within `--tolerance` of its best value for the
rest of the run.  The recommended cut is the 90th percentile over runs: cutting
at the mean would truncate half of them.

    python -m cnn_poolings.scripts.analyse_epoch_cut runs/*_epochs.csv
"""
import argparse
import glob

import numpy as np
import pandas as pd


def cut_epoch(val_loss, tolerance):
    """
    First epoch after which val_loss never improves by more than `tolerance`.

    Deliberately not "epoch of the minimum": a run that wanders down by 1e-4 for
    twenty epochs has a late minimum and no useful training left in it.
    """
    v = np.asarray(val_loss, dtype=float)
    best = np.minimum.accumulate(v)
    final_best = best[-1]
    reached = np.where(best <= final_best + tolerance)[0]
    return int(reached[0]) + 1 if len(reached) else len(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+', help='one or more *_epochs.csv')
    ap.add_argument('--tolerance', type=float, default=0.01,
                    help='val_loss slack that counts as "no longer improving"')
    ap.add_argument('--percentile', type=float, default=90.0)
    args = ap.parse_args()

    files = [p for pattern in args.paths for p in glob.glob(pattern)]
    if not files:
        raise SystemExit(f'no files matched {args.paths}')
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    if 'val_loss' not in df:
        raise SystemExit('no val_loss column; was the runner given validation data?')

    rows = []
    for (arm, seed, repeat), g in df.groupby(['arm', 'seed', 'repeat']):
        g = g.sort_values('epoch')
        rows.append({'arm': arm, 'seed': seed, 'repeat': repeat,
                     'epochs_run': int(g['epoch'].max()),
                     'cut_epoch': cut_epoch(g['val_loss'], args.tolerance),
                     'best_epoch': int(g.loc[g['val_loss'].idxmin(), 'epoch']),
                     'final_val_acc': float(g['val_accuracy'].iloc[-1] * 100)
                     if 'val_accuracy' in g else float('nan')})
    per_run = pd.DataFrame(rows)

    print('\nPer-run cut epoch (val_loss within '
          f'{args.tolerance} of its best from here on):\n')
    print(per_run.to_string(index=False))

    print('\nPer arm:\n')
    print(per_run.groupby('arm')[['cut_epoch', 'best_epoch', 'epochs_run']]
          .agg(['mean', 'max']).round(1).to_string())

    budget = int(per_run['epochs_run'].max())
    cut = int(np.ceil(np.percentile(per_run['cut_epoch'], args.percentile)))
    saved = 1.0 - cut / budget
    print(f'\nRecommended --epochs: {cut}  '
          f'(p{args.percentile:.0f} over {len(per_run)} runs, budget was {budget})')
    print(f'Compute saved per run: {saved * 100:.1f}%')
    print('\n  Applies only to this backbone/dataset/LR schedule.  Re-measure when '
          'any of them changes -- and cut on validation, never on test.')


if __name__ == '__main__':
    main()
