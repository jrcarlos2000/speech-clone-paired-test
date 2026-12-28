#!/bin/bash
cd ~/svd; export HF_HOME=/opt/dlami/nvme/svd/hf SVD=$HOME/svd SVD_MODELS=$HOME/svd/models TMPDIR=/opt/dlami/nvme/svd/tmp OMP_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 CUDA_MPS_PIPE_DIRECTORY=$HOME/svd/tmp/mps CUDA_MPS_LOG_DIRECTORY=$HOME/svd/tmp/mpslog
exec envs/main/bin/python neural.py encodec > log/encodec 2>&1
