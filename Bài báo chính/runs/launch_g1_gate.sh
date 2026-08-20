#!/bin/bash
# Cong chan G1 (DFKM_POOLING_PLAN.md 6/Giai doan 1).
# 1.1 tran oracle + 1.2 quet m, ca hai deu la screening (chi nhin validation).
source ~/dacn-venv/bin/activate
cd "/mnt/d/DACN/Bài báo chính/runs"
export PYTHONPATH="/mnt/d/DACN/Bài báo chính"
BACKBONE=${BACKBONE:-mini_alexnet}
DATASET=${DATASET:-imagenette}
EPOCHS=${EPOCHS:-50}
SEEDS=${SEEDS:-"100 101 102 103 104"}

mkdir -p g1_oracle && cd g1_oracle
python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone "$BACKBONE" --dataset "$DATASET" --mode screening \
    --arms mavg oracle_global oracle_conv --baseline mavg \
    --seeds $SEEDS --epochs "$EPOCHS" --lr-schedule fixed \
    --out-prefix g11_oracle
cd ..

mkdir -p g1_msweep && cd g1_msweep
python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone "$BACKBONE" --dataset "$DATASET" --mode screening \
    --arms 'mavg[m=1.1]' 'mavg[m=1.25]' 'mavg[m=1.5]' mavg 'mavg[m=3.0]' 'mavg[m=5.0]' \
    --baseline mavg --seeds $SEEDS --epochs "$EPOCHS" --lr-schedule fixed \
    --out-prefix g12_msweep
