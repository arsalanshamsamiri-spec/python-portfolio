#!/bin/bash
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
P=$1
r() { t=$1; shift; ../.venv/bin/python phase_net/train.py ${P}_$t --snap $P --w 24 --epochs 100 --seeds 3 "$@" 2>&1 | grep -E "^train|ENSEMBLE|Error|Trace" | cut -c1-200 | sed "s/^/$t: /"; }
r base
r g --gdata ge,gt,x --amp
./run.sh phase_net/val_gpu.py ${P}_base ${P}_g 2>&1 | grep -v -i warn
