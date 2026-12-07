#!/bin/zsh
cd "$(dirname "$0")/.."
until [ -f skull_model/cache/tr_z136_a+070__layered_eq_flat.npy ]; do sleep 10; done
kill 26013; sleep 1; pkill -f kw_26013_
until [ -f skull_model/cache/tr_z160_a+160__ct.npy ]; do sleep 10; done
kill 26012; sleep 1; pkill -f kw_26012_
S1=z160_a+160,z136_a+070,z148_a+160,z160_a+205,z160_a+265,z172_a+145,z172_a+205,p1150,p1151,p1152
nohup ./run.sh skull_model/run_cases.py $S1 ct,layered_eq_flat 0 2 > skull_model/log_s1b_0.txt 2>&1 &
nohup ./run.sh skull_model/run_cases.py $S1 ct,layered_eq_flat 1 2 > skull_model/log_s1b_1.txt 2>&1 &
