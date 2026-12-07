#!/bin/bash
# usage: phase_net/sweep.sh <prefix> ; runs a set of configs sequentially
P=$1; shift
cd "$(dirname "$0")/.."
run() { t=$1; shift; ../.venv/bin/python phase_net/train.py ${P}_$t --snap $P "$@" 2>&1 | grep -E "ENSEMBLE|train |Error|Trace" | cut -c1-260 | sed "s/^/$t: /"; }
run base --w 24 --epochs 100 --seeds 3
run align --w 24 --epochs 100 --seeds 3 --align
run bb --w 24 --epochs 100 --seeds 3 --pings bb0
run pw --w 24 --epochs 100 --seeds 3 --pings pw1200
run noaux --w 24 --epochs 100 --seeds 3 --aux_w 0
run nograd --w 24 --epochs 100 --seeds 3 --grad_w 0
run ew1 --w 24 --epochs 100 --seeds 3 --ernie_w 1
run w32d3 --w 32 --epochs 100 --seeds 3 --drop 0.3
