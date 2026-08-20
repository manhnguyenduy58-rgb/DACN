#!/bin/bash
source ~/dacn-venv/bin/activate
cd "/mnt/d/DACN/Bài báo chính/runs"
mkdir -p g03_noise_floor && cd g03_noise_floor
export PYTHONPATH="/mnt/d/DACN/Bài báo chính"
exec python -m cnn_poolings.scripts.run_noise_floor \
    --backbone mini_alexnet --dataset imagenette --split-mode official \
    --arms mavg mmax --seeds 100 101 102 103 104 \
    --repeat-seed 100 --repeat-n 3 \
    --epochs 50 --batch-size 32 --lr-schedule fixed
