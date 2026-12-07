#!/bin/zsh
# usage: after.sh <pid> <run_cases args...>   waits for pid to exit, then runs
pid=$1; shift
while kill -0 $pid 2>/dev/null; do sleep 15; done
cd "$(dirname "$0")/.." && exec ./run.sh skull_model/run_cases.py "$@"
