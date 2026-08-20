#!/bin/bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv 2>/dev/null | tail -2
PID=$(pgrep -f run_noise_floor | head -1)
[ -n "$PID" ] && ps -o pid,etime,time,rss -p "$PID"
