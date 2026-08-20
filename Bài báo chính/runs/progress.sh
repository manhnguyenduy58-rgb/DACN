#!/bin/bash
L="/mnt/d/DACN/Bài báo chính/runs/${1:-g03_noise_floor}.log"
D="/mnt/d/DACN/Bài báo chính/runs/${1:-g03_noise_floor}"
echo "epochs logged: $(grep -cE '^[0-9]+/[0-9]+ -' "$L")"
echo "runs started:  $(grep -cE '^> ' "$L")"
grep -E '^> ' "$L" | tail -2
ls "$D" 2>/dev/null
for f in "$D"/*runs.csv; do [ -f "$f" ] && echo "rows: $(($(wc -l < "$f") - 1))"; done
