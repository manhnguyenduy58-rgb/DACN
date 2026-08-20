#!/bin/bash
# G0.3 da xong (14/14 run, xac nhan bang showruns.sh). Chay tiep:
#   G0.4 cat epoch -> G1.1 tran oracle -> G1.2 quet m
set -u
source ~/dacn-venv/bin/activate
cd "/mnt/d/DACN/Bài báo chính/runs"
export PYTHONPATH="/mnt/d/DACN/Bài báo chính"
export PYTHONUNBUFFERED=1
BACKBONE=mini_alexnet
DATASET=imagenette
SEEDS="100 101 102 103 104"

echo "[$(date +%H:%M:%S)] G0.4 cat epoch..."
EP=$(ls g03_noise_floor/*_epochs.csv 2>/dev/null | head -1)
CUT=50
if [ -n "$EP" ]; then
    python -m cnn_poolings.scripts.analyse_epoch_cut "$EP" > g04_epoch_cut.txt 2>&1
    N=$(grep -oP 'Recommended --epochs: \K[0-9]+' g04_epoch_cut.txt | head -1)
    if [ -n "$N" ] && [ "$N" -ge 25 ] && [ "$N" -le 50 ]; then CUT=$N; fi
fi
echo "$CUT" > g04_chosen_epochs.txt
echo "[$(date +%H:%M:%S)] G0.4 xong -> --epochs $CUT"

echo "[$(date +%H:%M:%S)] G1.1 tran oracle (3 arm x 5 seed)..."
mkdir -p g1_oracle
( cd g1_oracle && python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone "$BACKBONE" --dataset "$DATASET" --mode screening \
    --arms mavg oracle_global oracle_conv --baseline mavg \
    --seeds $SEEDS --epochs "$CUT" --lr-schedule fixed \
    --out-prefix g11_oracle ) > g1_oracle.log 2>&1
echo "[$(date +%H:%M:%S)] G1.1 xong."

echo "[$(date +%H:%M:%S)] G1.2 quet m (6 arm x 5 seed)..."
mkdir -p g1_msweep
( cd g1_msweep && python -m cnn_poolings.scripts.run_pooling_experiment \
    --backbone "$BACKBONE" --dataset "$DATASET" --mode screening \
    --arms 'mavg[m=1.1]' 'mavg[m=1.25]' 'mavg[m=1.5]' mavg 'mavg[m=3.0]' 'mavg[m=5.0]' \
    --baseline mavg --seeds $SEEDS --epochs "$CUT" --lr-schedule fixed \
    --out-prefix g12_msweep ) > g1_msweep.log 2>&1
echo "[$(date +%H:%M:%S)] G1.2 xong. Cong chan G1 hoan tat."
