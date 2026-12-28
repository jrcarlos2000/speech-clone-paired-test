#!/bin/bash
# after the two shards stop at their deadline (07:33 UTC): finish the missing held-out runs of seed 0, two at a time, with no new run after 07:42 UTC
cd ~/svd; S=/opt/dlami/nvme/svd; export HF_HOME=$S/hf TMPDIR=$S/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_MPS_PIPE_DIRECTORY=$S/tmp/mps CUDA_MPS_LOG_DIRECTORY=$S/tmp/mpslog DEADLINE=1798443720
mkdir -p lock3; A=(noroom six mit clean); H=(chatterbox f5 qwen); name() { echo "${A[$(($1 % 4))]}__${H[$((($1 - 20) / 4))]}__s0"; }
lane() { until [ -e done/rooms_$1 ]; do sleep 2; done; for i in 20 21 22 23 24 25 26 27 28 29 30 31; do n=$(name $i); [ -e score_rooms/$n.npz ] && continue; pgrep -f "train_rooms.py $i 100" > /dev/null && continue; mkdir lock3/$i 2>/dev/null || continue; envs/main/bin/python train_rooms.py $i 100 >> log/rooms3_$1 2>&1; done; touch done/rooms3_$1; }
lane 0 & lane 1 & wait
