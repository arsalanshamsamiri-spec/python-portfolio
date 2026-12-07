#!/bin/zsh
cd "$(dirname "$0")/.."
./run.sh threed/run3d.py --methods layered_true 140 0
./run.sh threed/run3d.py --methods oracle 155 0
./run.sh threed/run3d.py --methods layered_true 155 0
./run.sh threed/run3d.py --methods layered_e05 140 0
./run.sh threed/run3d.py --methods layered_e05 155 0
./run.sh threed/run3d.py --methods ct 155 0
./run.sh threed/run3d.py --methods layered_e10 140 0
./run.sh threed/run3d.py --methods layered_e10 155 0
./run.sh threed/run3d.py --methods oracle 140 25
./run.sh threed/run3d.py --methods layered_true 140 25
echo DRIVE_DONE
