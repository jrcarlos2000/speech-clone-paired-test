#!/bin/bash
# exploratory controls (x2/controls.py), scored after the planned work of each lane
cd ~/svd; S=/opt/dlami/nvme/svd; export HF_HOME=$S/hf TMPDIR=$S/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_MPS_PIPE_DIRECTORY=$S/tmp/mps CUDA_MPS_LOG_DIRECTORY=$S/tmp/mpslog
sc() { for k in 1 2 3 4 5 6 7 8; do until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -gt $2 ]; do sleep 3; done; WIN=win4 BATCH=32 envs/main/bin/python score.py $1 >> log/win4 2>&1 && return; sleep 5; done; echo "GAVE UP $1 win4" >> log/sched_fail; }
until [ -e done/s_small ]; do sleep 3; done; for d in w2vS-da w2vL-da mms300-da aasist; do sc $d 5000; done
until [ -e done/s_mid ]; do sleep 3; done; for d in mms1b-da xlsr1b-da; do sc $d 9000; done
until [ -e done/s_big ]; do sleep 3; done; sc xlsr2b-da 17000; touch done/win4
