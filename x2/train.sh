#!/bin/bash
# On the GPU box: two training processes fill the card beside cloning and scoring. Each waits for its inputs and for free memory; a run that dies for lack of memory is started again. usage: train.sh <deadline, unix time>
cd ~/svd; S=/opt/dlami/nvme/svd; export HF_HOME=$S/hf TMPDIR=$S/tmp SVD=$HOME/svd HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DEADLINE=$1
export CUDA_MPS_PIPE_DIRECTORY=$S/tmp/mps CUDA_MPS_LOG_DIRECTORY=$S/tmp/mpslog; wf() { until [ -e "$1" ]; do sleep 2; done; }
wf done/frozen; wf done/win1; wf done/trwin; wf done/env_main; wf done/render_ears_genuine
one() { for a in $(seq 12); do until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -gt 15000 ]; do sleep 5; done; envs/main/bin/python train_rooms.py $1 2 >> log/rooms$1 2>&1 && return; sleep 15; done; }
one 0 & sleep 45; one 1 & wait; touch done/rooms; echo ROOMS_ALL
