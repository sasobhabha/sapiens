#!/bin/bash
# run_mac_train.sh — durable multi-day training on this Mac.
#
# launchd (com.ancestral.train.plist) runs this at load and again on any
# unsuccessful exit. train_big700.py exits 75 at each --max-hours boundary
# after saving -last.pt, so the next segment reloads weights + AdamW moments
# + cosine position and continues the same total step budget (84228 steps x
# batch 16 x 511 bytes = ~688M bytes, ~2.2 days at 3.4-3.6k bytes/s here).
# Exit 0 happens only after BIG700_DONE; a crash is retried at most three
# times in a row, then a give-up marker stops launchd from spinning.
#
# Keep the lid open: caffeinate prevents idle sleep, but a closed lid on
# battery still sleeps the machine (see README.md).
set -u

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1
mkdir -p logs
export PYTHONPATH="$ROOT"

LOG="${LOG:-$ROOT/logs/mac-train.log}"
TOTAL_STEPS="${TOTAL_STEPS:-84228}"
SEGMENT_HOURS="${SEGMENT_HOURS:-7}"
CKPT="${CKPT:-ie_dlen/checkpoints/14-mac-proper.pt}"
GIVEUP="$ROOT/logs/.train_giveup"

if [ -f "$LOG" ] && grep -q BIG700_DONE "$LOG"; then
  echo "[run_mac_train] already complete: $LOG has BIG700_DONE"
  exit 0
fi

if [ -f "$GIVEUP" ]; then
  echo "[run_mac_train] a previous run gave up after three crashes."
  echo "  delete $GIVEUP to retry"
  exit 0
fi

# Single instance only: two trainers sharing --ckpt corrupt it.
if pgrep -f "ie_dlen[.]train_big700" > /dev/null 2>&1; then
  echo "[run_mac_train] another trainer is already running; exiting."
  exit 0
fi

# Keep the machine awake for as long as this script lives. On AC power
# this also prevents system sleep; -w ties it to our PID.
caffeinate -dimsu -w $$ &

FAILS=0
while :; do
  START=$(date +%s)
  python3 -m ie_dlen.train_big700 \
    --sanskrit --modern-frac 0.70 --stream-mb 1200 \
    --steps "$TOTAL_STEPS" --lr 3e-4 --batch 16 \
    --d 512 --layers 12 --heads 8 --kv 4 --ctx 512 \
    --eval-every 1000 --patience 8 --min-delta 0.002 --gate modern \
    --save-opt --max-hours "$SEGMENT_HOURS" \
    --init ie_dlen/checkpoints/13-english-repair-last.pt \
    --ckpt "$CKPT" \
    >> "$LOG" 2>&1
  CODE=$?
  END=$(date +%s)
  echo "[run_mac_train] segment exit ${CODE} after $((END - START))s" >> "$LOG"
  if [ "$CODE" -eq 0 ]; then
    break
  fi
  # 75 is the deliberate segment boundary (or a handled SIGTERM): the next
  # segment resumes from -last.pt, so it is not a failure.
  if [ "$CODE" -eq 75 ]; then
    FAILS=0
    continue
  fi
  # anything else is a real crash: retry, but three in a row must stop.
  FAILS=$((FAILS + 1))
  echo "[run_mac_train] crash ${FAILS} of 3 (exit ${CODE})" >> "$LOG"
  if [ "$FAILS" -ge 3 ]; then
    echo "[run_mac_train] 3 crashes in a row; stopping" >> "$LOG"
    touch "$GIVEUP"
    exit 1
  fi
  sleep 60
done
