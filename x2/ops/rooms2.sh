#!/bin/bash
# third training process: helps to finish the main block first (runs 19, 17, 18 of the list), then takes held-out runs of seed 0 from the far end; train_rooms.py skips runs that already exist
cd ~/svd; S=/opt/dlami/nvme/svd; export HF_HOME=$S/hf TMPDIR=$S/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_MPS_PIPE_DIRECTORY=$S/tmp/mps CUDA_MPS_LOG_DIRECTORY=$S/tmp/mpslog DEADLINE=1798443180
until [ -e done/s_big ]; do sleep 2; done
for i in 19 17 18 31 30 29 28 27 26 25 24 23 22 21 20; do until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -gt 10000 ]; do sleep 3; done; envs/main/bin/python train_rooms.py $i 100 >> log/rooms2 2>&1; done; touch done/rooms_2
