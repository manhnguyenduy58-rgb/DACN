#!/bin/bash
# Khoi dong lai sau khi WSL bi restart giua G1.1. G0.3/G0.4 da xong va an toan.
# Chay: G1.1 tran oracle -> G1.2 quet m, --epochs 47 (chot G0.4), seed sang 100-104.
set -u
source ~/dacn-venv/bin/activate
cd "/mnt/d/DACN/Bài báo chính/runs"
export PYTHONPATH="/mnt/d/DACN/Bài báo chính"
export PYTHONUNBUFFERED=1
BACKBONE=mini_alexnet
DATASET=imagenette
SEEDS="100 101 102 103 104"
CUT=47

echo "[$(date '+%F %H:%M:%S')] G1.1 tran oracle (3 arm x 5 seed, epochs=$CUT)..."
mkdir -p g1_oracle
( cd g1_oracle && python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone "$BACKBONE" --dataset "$DATASET" --mode screening \
    --arms mavg oracle_global oracle_conv --baseline mavg \
    --seeds $SEEDS --epochs "$CUT" --lr-schedule fixed \
    --out-prefix g11_oracle ) > g1_oracle2.log 2>&1
echo "[$(date '+%F %H:%M:%S')] G1.1 xong."

echo "[$(date '+%F %H:%M:%S')] G1.2 quet m (6 arm x 5 seed, epochs=$CUT)..."
mkdir -p g1_msweep
( cd g1_msweep && python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone "$BACKBONE" --dataset "$DATASET" --mode screening \
    --arms 'mavg[m=1.1]' 'mavg[m=1.25]' 'mavg[m=1.5]' mavg 'mavg[m=3.0]' 'mavg[m=5.0]' \
    --baseline mavg --seeds $SEEDS --epochs "$CUT" --lr-schedule fixed \
    --out-prefix g12_msweep ) > g1_msweep2.log 2>&1
echo "[$(date '+%F %H:%M:%S')] G1.2 xong. Cong chan G1 hoan tat."
echo "G1_ALL_DONE" > g1_done.marker
