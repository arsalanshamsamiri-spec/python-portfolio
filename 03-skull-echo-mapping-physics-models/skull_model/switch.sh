#!/bin/zsh
cd "$(dirname "$0")/.."
sw() { f=$1; pid=$2; n=$3
  until [ -f $f ]; do sleep 5; done
  kill $pid; sleep 1; pkill -f kw_${pid}_
  nohup ./run.sh skull_model/worker.py > skull_model/log_worker_$n.txt 2>&1 &
}
sw skull_model/cache/truth_z160_a+205.npz 32883 1 &
sw skull_model/cache/tr_z160_a+160__layered_eq_flat.npy 32882 0 &
wait
