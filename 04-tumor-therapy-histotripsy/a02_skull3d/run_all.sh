#!/bin/bash
# A02 full-helmet 3D runs: tumour centre first (2 threads), then edge + deep in parallel (1 thread each)
cd /home/user/work/sonic-eeg-code/ablate
export OMP_NUM_THREADS=1
python A02_full_helmet_3d.py ../m2m_ernie --target centre --box 128 --threads 2 > /home/user/work/runs/a02_skull3d/log_centre.txt 2>&1
python A02_full_helmet_3d.py ../m2m_ernie --target edge   --box 128 --threads 1 > /home/user/work/runs/a02_skull3d/log_edge.txt 2>&1 &
python A02_full_helmet_3d.py ../m2m_ernie --target deep   --box 134 --shift 20 --threads 1 > /home/user/work/runs/a02_skull3d/log_deep.txt 2>&1 &
wait
