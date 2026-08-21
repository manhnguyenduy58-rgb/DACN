"""
Phan tich G3 - gop CSV tu nhieu lan chay (may bi tat giua chung).

CSV bi tach lam 3 vi sweep phai khoi dong lai hai lan:
  g3_screen_*      seed 100 (6 arm) + seed 101 (5 arm)
  g3_resume_s101_* seed 101, arm m2_spatial con thieu
  g3_resume_rest_* seed 102-117 (6 arm)
Tat ca cung split_id va cung --epochs 47 nen gop duoc; script kiem tra dieu do.
"""
import glob
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

ARMS = ['mavg', 'mmax', 'dfkm', 'dfkm_aux', 'm1_affine', 'm2_spatial']
BASE = 'mavg'


def load(pattern_dir):
    files = sorted(glob.glob(f'{pattern_dir}/*_runs.csv'))
    if not files:
        raise SystemExit(f'khong tim thay CSV trong {pattern_dir}')
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f'Gop {len(files)} file: {[f.split("/")[-1] for f in files]}')

    # Bat buoc: moi run phai cung split va cung so epoch, neu khong thi khong gop duoc
    for col in ('split_id', 'epochs_run'):
        vals = set(df[col])
        if len(vals) > 1:
            print(f'  [!] CANH BAO: {col} khong dong nhat: {vals}')
    df = df.drop_duplicates(subset=['arm', 'seed', 'repeat'], keep='first')
    return df


def paired(df, arm, base, metric='val_acc'):
    wide = df.pivot_table(index='seed', columns='arm', values=metric)
    if arm not in wide or base not in wide:
        return None
    d = (wide[arm] - wide[base]).dropna().to_numpy(float)
    n = len(d)
    if n < 2:
        return None
    mean, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    crit = stats.t.ppf(0.975, n - 1)
    p = float(2 * stats.t.sf(abs(mean / se), n - 1)) if se > 0 else float('nan')
    try:
        w = float(stats.wilcoxon(d).pvalue)
    except ValueError:
        w = float('nan')
    return {'arm': arm, 'n': n, 'mean': mean, 'sd': sd,
            'lo': mean - crit * se, 'hi': mean + crit * se,
            'p': p, 'wilcoxon': w, 'wins': int((d > 0).sum())}


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else 'g3_screen'
    df = load(d)
    print(f'\nTong: {len(df)} run, {df["seed"].nunique()} seed\n')

    counts = df.groupby('arm')['seed'].nunique()
    print('So seed moi arm:'); print(counts.to_string()); print()

    print('=== Val accuracy tuyet doi ===')
    agg = df.groupby('arm')['val_acc'].agg(['mean', 'std', 'min', 'max', 'count'])
    print(agg.round(3).to_string()); print()

    print(f'=== Paired vs {BASE} (val_acc) ===')
    rows = [r for a in ARMS if a != BASE for r in [paired(df, a, BASE)] if r]
    for r in rows:
        star = '  <-- CI loai tru 0' if (r['lo'] > 0 or r['hi'] < 0) else ''
        print(f"{r['arm']:>12}: {r['mean']:+7.3f} pp  CI95=[{r['lo']:+7.3f},{r['hi']:+7.3f}]"
              f"  p={r['p']:.4f}  wilcox={r['wilcoxon']:.4f}  thang {r['wins']}/{r['n']}{star}")

    print(f'\n=== Paired vs mmax (baseline thu hai) ===')
    for a in ARMS:
        if a in ('mavg', 'mmax'):
            continue
        r = paired(df, a, 'mmax')
        if r:
            star = '  <-- CI loai tru 0' if (r['lo'] > 0 or r['hi'] < 0) else ''
            print(f"{r['arm']:>12}: {r['mean']:+7.3f} pp  CI95=[{r['lo']:+7.3f},{r['hi']:+7.3f}]"
                  f"  p={r['p']:.4f}  thang {r['wins']}/{r['n']}{star}")

    print('\n=== Phan ky ===')
    for arm, g in df.groupby('arm'):
        n, k = len(g), int((~g['converged'].astype(bool)).sum())
        print(f'{arm:>12}: {k}/{n} phan ky')

    print('\n=== Overfit (train - val) ===')
    df = df.copy()
    df['gap'] = df['final_train_acc'] - df['val_acc']
    print(df.groupby('arm')['gap'].agg(['mean', 'std']).round(2).to_string())


if __name__ == '__main__':
    main()
