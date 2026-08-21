"""
Dung lai 3 dong _runs.csv bi ghi de cho seed 109 (mavg, mmax, dfkm).

Vi sao mat: orchestrate_g3_r3.sh cd vao thu muc goc nen runner ghi CSV ra goc.
Watchdog keo file ve g3_screen/ luc 12:25; runner sau do TAO LAI file moi o goc
(chi chua cac run tu do tro di, khong tich luy) va lan don thu hai da mv -f de
ban 5 dong len ban 3 dong.  Ba dong dau bien mat khoi _runs.csv.

Vi sao khoi phuc duoc: _epochs.csv ghi tung epoch va KHONG bi ghi de theo cach
do -- no van giu day du lich su cua ca 3 run.  Cac cot cua _runs.csv deu suy ra
duoc tu day (val_acc = val_accuracy epoch cuoi, best_* = epoch tot nhat), tru
val_f1 va train_s la khong co trong _epochs.csv.

Cac cot khong suy ra duoc se de trong thay vi doan: analyse_g3.py chi dung
val_acc / converged / arm / seed / split_id, nen cac dong nay van ghep cap duoc
binh thuong.  val_f1 de trong la trung thuc; dien so bia se lam ban du lieu.
"""
import csv
import glob
import os
import sys

SCREEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'g3_screen')
# LOST = None -> khoi phuc MOI (arm,seed) co trong _epochs.csv nhung thieu trong
# _runs.csv.  Danh sach co dinh khong con dung: watchdog da ghi de nhieu lan voi
# tap run mat khac nhau moi lan.
LOST = None


def load_epochs(path):
    per = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            key = (r['arm'], int(r['seed']))
            per.setdefault(key, []).append(r)
    return per


def main():
    # Gop epochs tu CA HAI noi (goc du an va g3_screen).  Watchdog da ghi de qua
    # lai nen ban day du nhat co the nam o ben nao; hop cua hai ben moi la tap
    # thuc su da chay.
    root = os.path.dirname(SCREEN)
    proj = os.path.dirname(root)
    ep_files = (glob.glob(os.path.join(SCREEN, 'g3_r3_rest_*_epochs.csv'))
                + glob.glob(os.path.join(proj, 'g3_r3_rest_*_epochs.csv')))
    run_files = glob.glob(os.path.join(SCREEN, 'g3_r3_rest_*_runs.csv'))
    if not ep_files or not run_files:
        sys.exit('khong tim thay file g3_r3_rest_*')
    run_path = run_files[0]

    per = {}
    for p in ep_files:
        for k, v in load_epochs(p).items():
            # Giu ban co nhieu epoch nhat neu ca hai ben deu co
            if k not in per or len(v) > len(per[k]):
                per[k] = v

    with open(run_path) as fh:
        rdr = csv.DictReader(fh)
        header = rdr.fieldnames
        have = {(r['arm'], int(r['seed'])) for r in rdr}

    # Mot dong con nguyen ven de lay cac gia tri khong doi giua cac arm
    with open(run_path) as fh:
        template = next(csv.DictReader(fh))

    targets = LOST if LOST is not None else sorted(per.keys(), key=lambda k: (k[1], k[0]))

    added = []
    for arm, seed in targets:
        if (arm, seed) in have:
            print(f'  bo qua {arm}/{seed}: da co trong _runs.csv')
            continue
        rows = per.get((arm, seed))
        if not rows:
            print(f'  !! {arm}/{seed}: khong co trong _epochs.csv, khong khoi phuc duoc')
            continue
        rows.sort(key=lambda r: int(r['epoch']))
        # Bo run dang chay do: chua du 47 epoch thi khong phai mot run hoan chinh
        # va khong duoc phep vao phan tich ghep cap.  Runner se tu ghi no khi xong.
        if len(rows) < 47:
            print(f'  bo qua {arm}/{seed}: moi {len(rows)}/47 epoch, dang chay do')
            continue
        last = rows[-1]
        best = max(rows, key=lambda r: float(r['val_accuracy']))

        out = {c: '' for c in header}
        out.update({
            'dataset': template['dataset'],
            'backbone': template['backbone'],
            'arm': arm,
            'seed': str(seed),
            'repeat': '0',
            'split_id': template['split_id'],
            'mode': template['mode'],
            'val_acc': str(float(last['val_accuracy']) * 100),
            'best_val_acc': str(float(best['val_accuracy']) * 100),
            'best_epoch': best['epoch'],
            'final_train_acc': str(float(last['accuracy']) * 100),
            'epochs_run': last['epoch'],
            'converged': 'True',
            'test_acc': 'nan',
            'test_f1': 'nan',
        })
        added.append(out)
        print(f'  khoi phuc {arm}/{seed}: val_acc={out["val_acc"][:6]} '
              f'best_epoch={out["best_epoch"]} epochs={out["epochs_run"]}')

    if not added:
        print('khong co gi de them.')
        return

    with open(run_path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        for row in added:
            w.writerow(row)
    print(f'da them {len(added)} dong vao {os.path.basename(run_path)}')


if __name__ == '__main__':
    main()
