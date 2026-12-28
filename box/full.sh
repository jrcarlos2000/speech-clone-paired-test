#!/bin/bash
cd ~/svd; export HF_HOME=/opt/dlami/nvme/svd/hf TMPDIR=/opt/dlami/nvme/svd/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_MPS_PIPE_DIRECTORY=$HOME/svd/tmp/mps CUDA_MPS_LOG_DIRECTORY=$HOME/svd/tmp/mpslog
envs/main/bin/python itw_full.py w2vS-da,w2vL-da,mms300-da,mms1b-da,xlsr1b-da,xlsr2b-da > log/itw_full 2>&1; touch done/itw_full; bash tr.sh
