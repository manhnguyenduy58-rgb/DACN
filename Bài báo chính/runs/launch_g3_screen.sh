#!/bin/bash
# G3 - sang co che tren seed sang, CHI nhin validation (PROMPT.md 5b).
# SEEDS phai chot tu bang power cua G0.3 truoc khi chay.
set -e
source ~/dacn-venv/bin/activate
cd "/mnt/d/DACN/Bài báo chính/runs"
export PYTHONPATH="/mnt/d/DACN/Bài báo chính"
BACKBONE=${BACKBONE:-mini_alexnet}
DATASET=${DATASET:-imagenette}
EPOCHS=${EPOCHS:-50}
SEEDS=${SEEDS:?chot n tu bang power G0.3 truoc, vd: SEEDS="100 101 102 103 104"}

mkdir -p g3_screen && cd g3_screen
python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone "$BACKBONE" --dataset "$DATASET" --mode screening \
    --arms mavg mmax dfkm dfkm_aux m1_affine m2_spatial \
    --baseline mavg --seeds $SEEDS --epochs "$EPOCHS" --lr-schedule fixed \
    --out-prefix g3_screen
