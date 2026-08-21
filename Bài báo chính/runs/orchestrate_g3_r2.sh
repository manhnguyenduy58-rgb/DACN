#!/bin/bash
# G3 RESUME lan 2, sau khi may tat luc ~20:00.
# Da co 23 run: seed 100,101,102 du 6 arm; seed 103 thieu m2_spatial.
# Chay tiep: buoc 1 = bu seed 103, buoc 2 = seed 104-117 (14 seed x 6 arm = 84 run).
set -u
source ~/dacn-venv/bin/activate
cd "/mnt/d/DACN/Bài báo chính/runs"
export PYTHONPATH="/mnt/d/DACN/Bài báo chính"
export PYTHONUNBUFFERED=1
mkdir -p g3_screen

echo "[$(date '+%F %H:%M:%S')] buoc 1: bu seed 103 arm m2_spatial..."
( cd g3_screen && python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone mini_alexnet --dataset imagenette --mode screening \
    --arms m2_spatial --baseline m2_spatial \
    --seeds 103 --epochs 47 --lr-schedule fixed \
    --out-prefix g3_r2_s103 ) > g3_r2_s103.log 2>&1
echo "[$(date '+%F %H:%M:%S')] buoc 1 xong."

echo "[$(date '+%F %H:%M:%S')] buoc 2: seed 104-117, 6 arm (84 run)..."
( cd g3_screen && python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone mini_alexnet --dataset imagenette --mode screening \
    --arms mavg mmax dfkm dfkm_aux m1_affine m2_spatial \
    --baseline mavg \
    --seeds 104 105 106 107 108 109 110 111 112 113 114 115 116 117 \
    --epochs 47 --lr-schedule fixed \
    --out-prefix g3_r2_rest ) > g3_r2_rest.log 2>&1
echo "[$(date '+%F %H:%M:%S')] G3 hoan tat."
echo "G3_DONE" > g3_done.marker
