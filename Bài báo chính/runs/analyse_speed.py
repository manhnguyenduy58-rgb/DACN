"""
Chi phi tinh toan cua tung arm: thoi gian huan luyen, tham so, FLOPs.

Luu y ve train_s: no do thoi gian tuong (wall clock) cua CA run, nen bao gom
ca thoi gian XLA bien dich (3-5 phut moi lan doi arm) chu khong chi thoi gian
train.  Vi vay train_s KHONG phai thuoc do sach cua toc do mo hinh; no tra loi
cau hoi "chay het sweep mat bao lau" chu khong phai "tang pooling nay nhanh
hay cham".

Thuoc do sach hon la FLOPs va so tham so -- chung tinh tu kien truc, khong bi
nhieu boi bien dich hay tai may.  Ca hai deu co san trong CSV.

Cac dong khoi phuc tu _epochs.csv khong co train_s (de trong), nen chung bi loai
khoi thong ke thoi gian nhung van dung duoc cho FLOPs/params.
"""
import csv
import glob
import os
import statistics as st

SCREEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'g3_screen')
ARMS = ['mavg', 'mmax', 'dfkm', 'dfkm_aux', 'm1_affine', 'm2_spatial']


def main():
    rows = []
    for f in glob.glob(os.path.join(SCREEN, '*_runs.csv')):
        with open(f) as fh:
            rows.extend(csv.DictReader(fh))

    # Khu trung lap theo (arm, seed): recover_109.py co the da them lai mot so dong
    seen, uniq = set(), []
    for r in rows:
        k = (r['arm'], r['seed'])
        if k not in seen:
            seen.add(k)
            uniq.append(r)

    print(f'Tong {len(uniq)} run\n')

    print('=== Chi phi kien truc (tinh tu mo hinh, khong nhieu) ===')
    print(f"{'arm':12s} {'params':>10s} {'FLOPs':>13s} {'d_params':>10s} {'d_FLOPs':>10s}")
    base_p = base_f = None
    stats = {}
    for a in ARMS:
        rs = [r for r in uniq if r['arm'] == a]
        if not rs:
            continue
        p = int(rs[0]['n_params'])
        fl = int(rs[0]['flops'])
        stats[a] = (p, fl)
        if a == 'mavg':
            base_p, base_f = p, fl
    for a in ARMS:
        if a not in stats:
            continue
        p, fl = stats[a]
        dp = f'{p - base_p:+,}' if base_p else '-'
        df = f'{(fl / base_f - 1) * 100:+.2f}%' if base_f else '-'
        print(f'{a:12s} {p:>10,} {fl:>13,} {dp:>10s} {df:>10s}')

    print('\n=== Thoi gian chay thuc te (co ca XLA compile) ===')
    print(f"{'arm':12s} {'n':>3s} {'trung binh':>11s} {'do lech':>9s} {'min':>8s} {'max':>8s}  vs mavg")
    ts = {}
    for a in ARMS:
        v = [float(r['train_s']) for r in uniq
             if r['arm'] == a and r.get('train_s') not in (None, '', 'nan')]
        if v:
            ts[a] = v
    base_t = st.mean(ts['mavg']) if 'mavg' in ts else None
    for a in ARMS:
        if a not in ts:
            continue
        v = ts[a]
        sd = st.stdev(v) if len(v) > 1 else 0.0
        rel = f'{st.mean(v) / base_t:.2f}x' if base_t else '-'
        print(f'{a:12s} {len(v):>3d} {st.mean(v):>10.1f}s {sd:>8.1f}s '
              f'{min(v):>7.1f}s {max(v):>7.1f}s  {rel:>6s}')

    n_missing = sum(1 for r in uniq if r.get('train_s') in (None, '', 'nan'))
    if n_missing:
        print(f'\n({n_missing} run khoi phuc tu _epochs.csv khong co train_s, '
              f'da loai khoi thong ke thoi gian)')


if __name__ == '__main__':
    main()
