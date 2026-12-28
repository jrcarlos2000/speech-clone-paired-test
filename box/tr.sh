#!/bin/bash
cd ~/svd; export HF_HOME=/opt/dlami/nvme/svd/hf SVD=$HOME/svd SVD_MODELS=$HOME/svd/models TMPDIR=/opt/dlami/nvme/svd/tmp OMP_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 CUDA_MPS_PIPE_DIRECTORY=$HOME/svd/tmp/mps CUDA_MPS_LOG_DIRECTORY=$HOME/svd/tmp/mpslog
envs/main/bin/python train.py aasist 0 1 > log/tr_aasist0 2>&1; touch done/tr_aasist6
