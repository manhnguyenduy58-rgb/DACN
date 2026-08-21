#!/usr/bin/env bash
# Liet ke chinh xac (seed, arm) con thieu, doc tu CSV thuc te.
# Khong doan truoc: moi lan mat dien tap con thieu lai khac nhau.
cd "/mnt/d/DACN/Bài báo chính/runs/g3_screen" || exit 1
python3 - << 'PY'
import csv, glob, collections
seen = set()
for f in glob.glob('*_runs.csv'):
    with open(f) as fh:
        for r in csv.DictReader(fh):
            seen.add((int(r['seed']), r['arm']))
ARMS = ['mavg', 'mmax', 'dfkm', 'dfkm_aux', 'm1_affine', 'm2_spatial']
SEEDS = list(range(100, 118))
full, partial, empty = [], collections.defaultdict(list), []
for s in SEEDS:
    miss = [a for a in ARMS if (s, a) not in seen]
    if not miss:
        full.append(s)
    elif len(miss) == len(ARMS):
        empty.append(s)
    else:
        partial[s] = miss
print('seed DU 6 arm     :', full)
print('seed THIEU mot phan:', dict(partial))
print('seed CHUA co gi   :', empty)
print('tong con thieu    :', sum(len(v) for v in partial.values()) + len(empty)*len(ARMS))
PY
