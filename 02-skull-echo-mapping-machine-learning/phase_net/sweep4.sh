#!/bin/bash
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
while pgrep -f sweep3.sh > /dev/null; do sleep 10; done
P=s3
r() { t=$1; shift; ../.venv/bin/python phase_net/train.py ${P}_$t --snap $P --w 24 --epochs 100 --seeds 3 "$@" 2>&1 | grep -E "^train|ENSEMBLE|Error|Trace" | cut -c1-200 | sed "s/^/$t: /"; }
r gd --gdata ge,gt,x --amp --delay
./run.sh phase_net/val_gpu.py ${P}_gd 2>&1 | grep -v -i warn
