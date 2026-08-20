#!/bin/bash
# G3 RESUME sau khi may bi tat luc ~14:40 (WSL restart, mat tien trinh).
# Da co: seed 100 du 6 arm, seed 101 thieu m2_spatial. => chay tiep phan con thieu.
# CSV cu KHONG bi ghi de: out-prefix khac, gop lai khi phan tich.
set -u
source ~/dacn-venv/bin/activate
cd "/mnt/d/DACN/Bài báo chính/runs"
export PYTHONPATH="/mnt/d/DACN/Bài báo chính"
export PYTHONUNBUFFERED=1

mkdir -p g3_screen

# Buoc 1: bu arm con thieu cua seed 101
echo "[$(date '+%F %H:%M:%S')] G3-resume buoc 1: seed 101, arm m2_spatial..."
( cd g3_screen && python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone mini_alexnet --dataset imagenette --mode screening \
    --arms m2_spatial --baseline m2_spatial \
    --seeds 101 --epochs 47 --lr-schedule fixed \
    --out-prefix g3_resume_s101 ) > g3_resume_s101.log 2>&1
echo "[$(date '+%F %H:%M:%S')] buoc 1 xong."

# Buoc 2: 16 seed con lai, du 6 arm
echo "[$(date '+%F %H:%M:%S')] G3-resume buoc 2: seed 102-117, 6 arm (96 run)..."
( cd g3_screen && python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone mini_alexnet --dataset imagenette --mode screening \
    --arms mavg mmax dfkm dfkm_aux m1_affine m2_spatial \
    --baseline mavg \
    --seeds 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 \
    --epochs 47 --lr-schedule fixed \
    --out-prefix g3_resume_rest ) > g3_resume_rest.log 2>&1
echo "[$(date '+%F %H:%M:%S')] G3-resume xong."
echo "G3_DONE" > g3_done.marker
