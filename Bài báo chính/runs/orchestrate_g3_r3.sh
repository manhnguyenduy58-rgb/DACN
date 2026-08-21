#!/usr/bin/env bash
# Resume G3 lan 3, sau khi may tat luc ~06:00-07:22 ngay 21/08.
# Trang thai luc viet: 51/108 run.
#   seed 100-107 : du 6 arm
#   seed 108     : thieu dfkm_aux, m1_affine, m2_spatial
#   seed 109-117 : chua co gi
# Tong con thieu: 57 run.
#
# Hai buoc rieng vi seed 108 chi can 3 arm; gop chung se chay lai 3 arm da xong
# va lam ban du lieu paired (mot cap (seed,arm) xuat hien hai lan).
# --out-prefix moi de khong ghi de file cu; analyse_g3.py tu gop moi *_runs.csv.
set -u
cd "/mnt/d/DACN/Bài báo chính" || exit 1
source ~/dacn-venv/bin/activate
export PYTHONPATH="/mnt/d/DACN/Bài báo chính"
LOG="/mnt/d/DACN/Bài báo chính/runs/orchestrate_g3_r3.log"
RUNS="/mnt/d/DACN/Bài báo chính/runs"

echo "[$(date '+%F %T')] buoc 1: bu seed 108, 3 arm con thieu..." >> "$LOG"
python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone mini_alexnet --dataset imagenette --mode screening \
    --arms dfkm_aux m1_affine m2_spatial --baseline m1_affine \
    --seeds 108 --epochs 47 --lr-schedule fixed \
    --out-prefix g3_r3_s108 >> "$RUNS/g3_r3_s108.log" 2>&1
echo "[$(date '+%F %T')] buoc 1 xong." >> "$LOG"

echo "[$(date '+%F %T')] buoc 2: seed 109-117, 6 arm (54 run)..." >> "$LOG"
python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone mini_alexnet --dataset imagenette --mode screening \
    --arms mavg mmax dfkm dfkm_aux m1_affine m2_spatial --baseline mavg \
    --seeds 109 110 111 112 113 114 115 116 117 --epochs 47 --lr-schedule fixed \
    --out-prefix g3_r3_rest >> "$RUNS/g3_r3_rest.log" 2>&1
echo "[$(date '+%F %T')] buoc 2 xong." >> "$LOG"

touch "$RUNS/g3_done.marker"
echo "[$(date '+%F %T')] G3 HOAN TAT." >> "$LOG"
