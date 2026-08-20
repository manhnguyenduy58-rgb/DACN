#!/bin/bash
# G3 - sang co che tren seed sang, CHI nhin validation (PROMPT.md 5b).
# n=18 chot tu bang power G0.3 (sigma_paired=4.46pp, delta=3pp).
# Cong chan G1 da xac nhan tran 8.3 -> uu tien M1/M2, E1/E2 giu de do co che.
set -u
source ~/dacn-venv/bin/activate
cd "/mnt/d/DACN/Bài báo chính/runs"
export PYTHONPATH="/mnt/d/DACN/Bài báo chính"
export PYTHONUNBUFFERED=1
SEEDS="100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117"

echo "[$(date '+%F %H:%M:%S')] G3 sang M1/M2 (6 arm x 18 seed = 108 run, epochs=47)..."
mkdir -p g3_screen
( cd g3_screen && python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone mini_alexnet --dataset imagenette --mode screening \
    --arms mavg mmax dfkm dfkm_aux m1_affine m2_spatial \
    --baseline mavg --seeds $SEEDS --epochs 47 --lr-schedule fixed \
    --out-prefix g3_screen ) > g3_screen.log 2>&1
echo "[$(date '+%F %H:%M:%S')] G3 xong."
echo "G3_DONE" > g3_done.marker
