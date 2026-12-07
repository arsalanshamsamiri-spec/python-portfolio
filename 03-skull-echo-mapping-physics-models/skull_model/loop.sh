#!/bin/zsh
# one job per python process, so edits to core.py take effect at the next job
cd "$(dirname "$0")/.."
while [ ! -f skull_model/STOP ]; do ./run.sh skull_model/worker.py --once; sleep 2; done
