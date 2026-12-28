#!/bin/bash
# second training process with a lower memory limit (peak use is 7.9 GB); replaces the last line of sched.sh
cd ~/svd; S=/opt/dlami/nvme/svd; export HF_HOME=$S/hf TMPDIR=$S/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_MPS_PIPE_DIRECTORY=$S/tmp/mps CUDA_MPS_LOG_DIRECTORY=$S/tmp/mpslog DEADLINE=1798443180
for a in $(seq 12); do until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -gt 9500 ]; do sleep 3; done; envs/main/bin/python train_rooms.py 1 2 >> log/rooms1 2>&1 && break; sleep 10; done; touch done/rooms_1
