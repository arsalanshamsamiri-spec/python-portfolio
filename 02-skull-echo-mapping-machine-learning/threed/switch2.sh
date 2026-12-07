#!/bin/zsh
cd "$(dirname "$0")/.."
until grep -qE "TR z140_a\+00_ct|Traceback" threed/logs/drive3.log; do sleep 3; done
pkill -f "threed/drive3.sh"; pkill -f "threed/run3d.py"; sleep 1
pkill -f "kspaceFirstOrder.*threed/tmp"; sleep 2; rm -f threed/tmp/t3d_*(N)
echo switched; date
threed/drive4.sh > threed/logs/drive4.log 2>&1
