#!/bin/zsh
cd "$(dirname "$0")/.."
until grep -qE "TR water|Traceback" threed/logs/drive.log; do sleep 3; done
pkill -f "threed/drive.sh"; pkill -f "threed/run3d.py"; sleep 1
pkill -f "kspaceFirstOrder.*threed/tmp"; sleep 2; rm -f threed/tmp/*
echo switched; date
threed/drive2.sh > threed/logs/drive2.log 2>&1
