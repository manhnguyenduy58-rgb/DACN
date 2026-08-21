#!/usr/bin/env bash
# Giam sat sweep G3 den 06:00 sang.  Hai viec:
#   1. Ghi nhat ky tien do moi 15 phut (so run, GPU).
#   2. Neu orchestrator chet ma chua du 108 run, ghi canh bao ro rang vao log
#      de phien sau biet chinh xac no dung luc nao va con thieu bao nhieu.
# Khong tu dong relaunch: moi lan mat dien tap seed con thieu lai khac nhau,
# nen script resume phai duoc sinh tu du lieu CSV thuc te chu khong doan truoc.
RUNS="/mnt/d/DACN/Bài báo chính/runs"
LOG="$RUNS/watchdog_g3.log"
DEADLINE=$(date -d 'tomorrow 06:00' +%s)

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    # KHONG di chuyen file o day nua.  Da thu hai lan va ca hai lan deu lam MAT
    # du lieu:
    #   mv -n : runner tao lai file moi o goc sau moi lan don, nen tu lan hai tro
    #           di mv bi tu choi vi trung ten -> run moi ket lai o goc.
    #   mv -f : ban o goc KHONG tich luy (no chi chua cac run tu lan don truoc
    #           tro di), nen ghi de len ban trong g3_screen lam mat cac run cu.
    # Ca hai run 62 -> 55 deu tu day ra.  Viec hop nhat phai do recover_109.py
    # lam sau khi runner ket thuc, vi no doc _epochs.csv (khong bi anh huong) va
    # chi them nhung (arm,seed) con thieu.  Watchdog gio chi QUAN SAT.
    N=$( { cat "$RUNS"/g3_screen/*_runs.csv "$RUNS/.."/g3_r3_*_runs.csv; } 2>/dev/null \
         | grep '^imagenette' | cut -d, -f3,4 | sort -u | wc -l )
    if pgrep -f 'orchestrate_g3_r[0-9]*\.sh' > /dev/null; then
        GPU=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | head -1)
        echo "[$(date '+%F %T')] SONG  run=$N/108  gpu=$GPU" >> "$LOG"
    else
        if [ "$N" -ge 108 ]; then
            echo "[$(date '+%F %T')] HOAN TAT du 108 run." >> "$LOG"
            touch "$RUNS/g3_done.marker"
        else
            echo "[$(date '+%F %T')] !! CHET  orchestrator khong con chay, moi $N/108 run. Can script resume." >> "$LOG"
        fi
        break
    fi
    sleep 900
done
echo "[$(date '+%F %T')] watchdog ket thuc." >> "$LOG"
