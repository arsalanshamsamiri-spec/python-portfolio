#!/bin/zsh
cd "$(dirname "$0")/.."
./run.sh threed/run3d.py --fires naive,oracle,layered_true 140 0
./run.sh threed/run3d.py 155 0
./run.sh threed/run3d.py 140 25
./run.sh threed/run3d.py 155 25
./run.sh threed/run3d.py 125 0
./run.sh threed/run3d.py 125 25
echo DRIVE_DONE
