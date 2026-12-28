#!/bin/bash
# Score classes as soon as they are fully rendered, through a folder of links so half-written files are never read.
cd ~/svd; export HF_HOME=/opt/dlami/nvme/svd/hf TMPDIR=/opt/dlami/nvme/svd/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUDA_MPS_PIPE_DIRECTORY=$HOME/svd/tmp/mps CUDA_MPS_LOG_DIRECTORY=$HOME/svd/tmp/mpslog; M=envs/main/bin/python
for c in genuine qwen chatterbox; do
  until [ -e done/render_$c ]; do sleep 2; done; mkdir -p win_$c
  for k in clean pipeline mp3 opus phone room; do for s in dev test vctk; do ln -sf ../win/${s}__${c}__$k.npy win_$c/; done; done
  WIN=win_$c $M score.py xlsr2b-da,xlsr2b-nda,mms1b-da,mms1b-nda,xlsr1b-da,xlsr1b-nda >> log/early_$c 2>&1
done; touch done/early
