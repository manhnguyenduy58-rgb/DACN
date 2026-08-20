#!/bin/bash
# G4b - XAC NHAN. Mo test set DUNG MOT LAN (PROMPT.md 5c).
# Dieu kien vao: da khoa co che, hyperparameter, so epoch, lich LR.
# Seed 200..219 chua tung dung de sang.
set -e
source ~/dacn-venv/bin/activate
cd "/mnt/d/DACN/Bài báo chính/runs"
export PYTHONPATH="/mnt/d/DACN/Bài báo chính"
BACKBONE=${BACKBONE:-mini_alexnet}
DATASET=${DATASET:-imagenette}
EPOCHS=${EPOCHS:-50}
SEEDS=${SEEDS:?vd: SEEDS="200 201 202 203 204"}
WINNER=${WINNER:?arm ung vien da khoa}

read -p "Mo test set cho '$WINNER'. Chi lam mot lan. Tiep tuc? [y/N] " ok
[ "$ok" = "y" ] || exit 1

mkdir -p g4_confirm && cd g4_confirm
python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone "$BACKBONE" --dataset "$DATASET" --mode confirmation \
    --arms mavg mmax "$WINNER" m2_random m2_uniform ctrl_se ctrl_dwconv \
    --baseline mavg --seeds $SEEDS --epochs "$EPOCHS" --lr-schedule fixed \
    --out-prefix g4_confirm

python -m cnn_poolings.scripts.analyse_confirmation \
    --runs 'g4_confirm*_runs.csv' --preds-dir . \
    --baseline mavg mmax --candidates "$WINNER"
