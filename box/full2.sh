#!/bin/bash
cd ~/svd; export HF_HOME=/opt/dlami/nvme/svd/hf TMPDIR=/opt/dlami/nvme/svd/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_MPS_PIPE_DIRECTORY=$HOME/svd/tmp/mps CUDA_MPS_LOG_DIRECTORY=$HOME/svd/tmp/mpslog
while [ ! -f done/itw_full ]; do sleep 1; done
for p in $(ps -eo pid,args | grep "[p]ython train.py aasist" | awk '{print $1}') $(ps -eo pid,args | grep "[b]ash tr.sh" | awk '{print $1}'); do kill $p; done
envs/main/bin/python full_room.py w2vL-da,xlsr1b-da,mms1b-da,w2vS-da,mms300-da,xlsr2b-da > log/full_room 2>&1; touch done/full_room
