#!/usr/bin/env bash
# Lay mau GPU + tien trinh CPU cua runner, de phan biet:
#   - "dung that"  : process chet, khong con PID
#   - "dung tam"   : GPU 0% nhung CPU cua runner van tang -> XLA dang bien dich
for i in 1 2 3 4 5 6 7 8 9 10; do
    G=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | head -1)
    C=$(ps -p 5396 -o time --no-headers 2>/dev/null || echo "KHONG-CON")
    echo "$(date '+%T')  gpu=[$G]  cpu_runner=$C"
    sleep 3
done
