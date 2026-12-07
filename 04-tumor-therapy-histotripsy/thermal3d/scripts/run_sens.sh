#!/bin/bash
cd /home/user/work/runs/thermal3d
while pgrep -f val1mm.py >/dev/null; do sleep 20; done
export OMP_NUM_THREADS=1 WHICH=sens
BONE_ABS=0.5 TAG=_bone05 python plans.py hist 2 > sens_bone05.log 2>&1
T_WATER=20 TAG=_w20 python plans.py hist 2 > sens_w20.log 2>&1
H_WATER=200 TAG=_h200 python plans.py hist 2 > sens_h200.log 2>&1
