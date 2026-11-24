#!/usr/bin/env bash
# Checks the demo's output: it must finish, the pretrained policy must mostly succeed on setup A and fail on
# setup B, and fine-tuning must bring setup B back (best recipe at least 50%, every recipe clearly above zero).
#   ./run.sh --no-show | tee run.log && bash scripts/check_results.sh run.log
set -euo pipefail
LOG="$1"
grep -q "^SUMMARY" "$LOG" || { echo "FAIL: the demo did not finish"; exit 1; }
pct() { grep -E "$1" "$LOG" | tail -1 | grep -oE "[0-9.]+%" | tail -1 | tr -d %; }
A=$(pct "pretrained model on setup A"); B=$(pct "pretrained model on setup B")
echo "pretrained: setup A ${A}%  setup B ${B}%"
awk -v a="$A" -v b="$B" 'BEGIN { exit !(a >= 60 && b <= 20) }' || { echo "FAIL: expected the pretrained model to work on A and fail on B"; exit 1; }
BEST=0
for r in full lora frozen; do
  S=$(grep -E "^\s+$r\s" "$LOG" | grep -oE "[0-9.]+%" | tail -1 | tr -d %)
  echo "fine-tuned with $r: ${S}%"
  awk -v s="$S" 'BEGIN { exit !(s >= 15) }' || { echo "FAIL: $r recovered less than 15%"; exit 1; }
  BEST=$(awk -v s="$S" -v b="$BEST" 'BEGIN { print (s > b ? s : b) }')
done
awk -v b="$BEST" 'BEGIN { exit !(b >= 50) }' || { echo "FAIL: no recipe recovered at least 50%"; exit 1; }
echo "PASS"
