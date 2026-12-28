#!/bin/bash
# Exploratory, added after the test scores were opened: the six exploratory chains on VCTK.
cd ~/svd; export HF_HOME=/opt/dlami/nvme/svd/hf TMPDIR=/opt/dlami/nvme/svd/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=1 BATCH=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_MPS_PIPE_DIRECTORY=$HOME/svd/tmp/mps CUDA_MPS_LOG_DIRECTORY=$HOME/svd/tmp/mpslog; M=envs/main/bin/python
mkdir -p win_vx; for f in old/win/vctk__*.npy; do ln -sf ../$f win_vx/; done
while [ ! -f done/late_big ]; do sleep 3; done
for i in 1 2 3 4 5 6 7 8; do WIN=win_vx $M score.py w2vS-da,w2vL-da,mms300-da,mms1b-da,xlsr1b-da,xlsr2b-da,w2vS-nda,w2vL-nda,mms300-nda,mms1b-nda,xlsr1b-nda,xlsr2b-nda,aasist > log/extra 2>&1 && touch done/extra && break; sleep 6; done
