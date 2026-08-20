"""
Confirmation-stage statistics (PROMPT.md section 5c).

The seed-level paired t-test the runner prints is not the right instrument for a
difference measured on ONE shared test set: two models scored on the same images
have strongly correlated errors, so the quantity with the correct null is
McNemar's, computed over the images where the two models disagree (b, c).  This
script reads the per-run prediction files the runner saves in confirmation mode
and reports both, plus the multiplicity correction that section 5c requires when
the test set has been opened for more than one candidate.

    python -m cnn_poolings.scripts.analyse_confirmation \
        --runs mini_alexnet_imagenette_confirmation_*_runs.csv \
        --preds-dir . --baseline mavg --candidates m2_spatial
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

from ..data_splits import prepare_splits


def mcnemar(pred_a, pred_b, truth):
    """
    Exact McNemar on the discordant pairs.

    b = images A got right and B got wrong, c = the reverse.  Concordant pairs
    carry no information about the difference, which is exactly why accuracy
    differences on a shared test set have a much smaller standard error than the
    binomial formula for a single arm suggests.
    """
    a_ok, b_ok = pred_a == truth, pred_b == truth
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n = b + c
    p = float(stats.binomtest(b, n, 0.5).pvalue) if n else float('nan')
    se = np.sqrt(n) / len(truth) * 100 if n else float('nan')
    return {'b': b, 'c': c, 'discordant': n, 'p_mcnemar': p, 'se_pp': se}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def load_preds(preds_dir, prefix, arm, seeds):
    """Stack the per-seed prediction vectors an arm produced."""
    safe = ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in arm)
    out = {}
    for seed in seeds:
        matches = glob.glob(os.path.join(preds_dir,
                                         f'{prefix}*preds_{safe}_s{seed}r*.npy'))
        if matches:
            out[seed] = np.load(sorted(matches)[0])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', required=True, help='*_runs.csv globs')
    ap.add_argument('--preds-dir', default='.')
    ap.add_argument('--preds-prefix', default='')
    ap.add_argument('--baseline', nargs='+', default=['mavg', 'mmax'],
                    help='the acceptance condition is measured against BOTH')
    ap.add_argument('--candidates', nargs='+', required=True)
    ap.add_argument('--dataset', default=None, help='defaults to the CSV value')
    args = ap.parse_args()

    files = [p for pattern in args.runs for p in glob.glob(pattern)]
    if not files:
        raise SystemExit(f'no run files matched {args.runs}')
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df = df[df.get('mode', 'confirmation') == 'confirmation']
    if df.empty:
        raise SystemExit('no confirmation-mode rows: test accuracy was never computed')

    dataset = args.dataset or df['dataset'].iloc[0]
    (_, _, (_, y_te)), split_hash = prepare_splits(dataset, split_mode='official',
                                                   normalise=False)
    truth = np.argmax(y_te, axis=1)
    seen = set(df['split_id'])
    if seen != {split_hash}:
        print(f'  [!] split_id mismatch: rows carry {seen}, this split is '
              f'{split_hash}.  These runs are not on the locked test set.')

    wide = df.pivot_table(index='seed', columns='arm', values='test_acc')
    rows, pvals = [], []
    for cand in args.candidates:
        for base in args.baseline:
            d = (wide[cand] - wide[base]).dropna().to_numpy(float)
            n = len(d)
            sd = d.std(ddof=1) if n > 1 else float('nan')
            se = sd / np.sqrt(n) if n > 1 else float('nan')
            crit = stats.t.ppf(0.975, n - 1) if n > 1 else float('nan')
            p_t = float(2 * stats.t.sf(abs(d.mean() / se), n - 1)) if n > 1 and se else float('nan')
            try:
                p_w = float(stats.wilcoxon(d).pvalue)
            except ValueError:
                p_w = float('nan')

            row = {'candidate': cand, 'baseline': base, 'n_seeds': n,
                   'd_mean': round(float(d.mean()), 3),
                   'ci95_lo': round(float(d.mean() - crit * se), 3),
                   'ci95_hi': round(float(d.mean() + crit * se), 3),
                   'p_paired_t': round(p_t, 4), 'p_wilcoxon': round(p_w, 4),
                   'wins': int((d > 0).sum())}

            pa = load_preds(args.preds_dir, args.preds_prefix, cand, wide.index)
            pb = load_preds(args.preds_dir, args.preds_prefix, base, wide.index)
            shared = sorted(set(pa) & set(pb))
            if shared:
                # Pooled over seeds, as section 5c asks: one test set, all runs.
                row.update(mcnemar(np.concatenate([pa[s] for s in shared]),
                                   np.concatenate([pb[s] for s in shared]),
                                   np.tile(truth, len(shared))))
            rows.append(row)
            pvals.append(row['p_paired_t'])

    out = pd.DataFrame(rows)
    if len(pvals) > 1:
        out['p_holm'] = np.round(holm(np.nan_to_num(np.array(pvals), nan=1.0)), 4)
        print(f'\n  {len(pvals)} comparisons -> Holm-corrected column added '
              '(section 5c: every extra opening of the test set counts).')

    pd.set_option('display.width', 200)
    print('\n' + out.to_string(index=False))

    print('\nAcceptance condition (PROMPT.md): the lower CI bound must exceed 0 '
          'against BOTH baselines.')
    for cand in args.candidates:
        sub = out[out['candidate'] == cand]
        passed = bool((sub['ci95_lo'] > 0).all()) and len(sub) == len(args.baseline)
        five = bool((sub['ci95_lo'] > 5).all())
        verdict = 'PASSES' if passed else 'does NOT pass'
        print(f'  {cand}: {verdict}; '
              f'"at least 5 pp" claim {"allowed" if five else "NOT allowed"} '
              f'(needs lower bound > +5 pp)')

    if 'train_test_gap' in df:
        print('\nTrain-test gap:\n')
        print(df.groupby('arm')['train_test_gap'].agg(['mean', 'std']).round(2).to_string())
    print('\nParameters / FLOPs:\n')
    print(df.groupby('arm')[['n_params', 'flops']].first().to_string())


if __name__ == '__main__':
    main()
