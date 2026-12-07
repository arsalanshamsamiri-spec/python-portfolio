#!/bin/bash
# resume after container restart: edge + deep from caches, 2 threads each
cd /home/user/work/sonic-eeg-code/ablate
export OMP_NUM_THREADS=1
python A02_full_helmet_3d.py ../m2m_ernie --target edge --box 128 --threads 2 > /home/user/work/runs/a02_skull3d/log_edge.txt 2>&1 &
python A02_full_helmet_3d.py ../m2m_ernie --target deep --box 134 --shift 20 --threads 2 > /home/user/work/runs/a02_skull3d/log_deep.txt 2>&1 &
wait
