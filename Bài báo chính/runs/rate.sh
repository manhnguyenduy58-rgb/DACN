#!/bin/bash
L="/mnt/d/DACN/Bài báo chính/runs/${1:-g03_noise_floor}.log"
grep -E '^[0-9]+/[0-9]+ -' "$L" | tail -3
