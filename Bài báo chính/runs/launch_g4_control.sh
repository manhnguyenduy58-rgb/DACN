#!/bin/bash
# G4a - control bat buoc (PROMPT.md 4b), van la screening.
# Khong co buoc nay thi khong duoc quy cong cho FCM.
set -e
source ~/dacn-venv/bin/activate
cd "/mnt/d/DACN/Bài báo chính/runs"
export PYTHONPATH="/mnt/d/DACN/Bài báo chính"
BACKBONE=${BACKBONE:-mini_alexnet}
DATASET=${DATASET:-imagenette}
EPOCHS=${EPOCHS:-50}
SEEDS=${SEEDS:?chot n tu bang power G0.3 truoc}
WINNER=${WINNER:-m2_spatial}   # arm qua duoc vong sang
CTRL_RANDOM=${CTRL_RANDOM:-m2_random}
CTRL_UNIFORM=${CTRL_UNIFORM:-m2_uniform}

mkdir -p g4_control && cd g4_control
python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone "$BACKBONE" --dataset "$DATASET" --mode screening \
    --arms mavg "$WINNER" "$CTRL_RANDOM" "$CTRL_UNIFORM" ctrl_se ctrl_dwconv ctrl_conv \
    --baseline mavg --seeds $SEEDS --epochs "$EPOCHS" --lr-schedule fixed \
    --out-prefix g4_control
