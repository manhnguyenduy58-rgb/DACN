#!/bin/bash
F="$1"
python3 - "$F" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
cols = ['arm','seed','val_acc','best_val_acc','final_train_acc','converged','best_epoch']
print(' | '.join(f'{c:>15}' for c in cols))
for r in rows:
    vals = []
    for c in cols:
        v = r.get(c,'')
        try: v = f'{float(v):.3f}'
        except ValueError: pass
        vals.append(f'{v:>15}')
    print(' | '.join(vals))
print(f'\n{len(rows)} rows')
PY
