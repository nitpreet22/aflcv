#!/usr/bin/env bash
# Watch a colab_train.py run and never leave the VM idle: every 30 s, look at the cell log. On a traceback or
# error, stop the session (exit 1). On ALL DONE, download the round's files and stop the session (exit 0).
# `colab exec` doesn't return when a cell raises, so this, not exec's exit, decides when the VM goes.
#   tools/numbers/watch_train.sh <session> <log> <suffix>      e.g. ... small4 train_r3.log _r3 (run from the folder
#   holding the log; it downloads the round's files there)
set -uo pipefail
SESSION=$1 LOG=$2 SUFFIX=$3
while true; do
  sleep 30
  # an error raised in the cell (IPython's traceback); the CLI's own client tracebacks are drawn in boxes (╭)
  # and show up on healthy runs too, so they don't count
  if grep "Traceback (most recent call last)" "$LOG" 2>/dev/null | grep -qv "╭"; then
    echo "$(date -u +%H:%M) error in the cell: stopping $SESSION"; colab stop -s "$SESSION" > /dev/null 2>&1; exit 1
  fi
  if grep -q "ALL DONE" "$LOG" 2>/dev/null; then
    for f in summary$SUFFIX.json reads_small_mobilenet$SUFFIX.json reads_small_resnet18$SUFFIX.json \
             small_mobilenet$SUFFIX.pt small_resnet18$SUFFIX.pt; do
      colab download -s "$SESSION" "/content/small/$f" "$f" > /dev/null 2>&1 || echo "could not download $f"
    done
    echo "$(date -u +%H:%M) done: files downloaded, stopping $SESSION"; colab stop -s "$SESSION" > /dev/null 2>&1; exit 0
  fi
done
