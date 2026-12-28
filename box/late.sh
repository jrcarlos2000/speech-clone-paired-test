#!/bin/bash
# Finishes the scoring that ran out of GPU memory while two training jobs were running: small batches, retried.
cd ~/svd; export HF_HOME=/opt/dlami/nvme/svd/hf TMPDIR=/opt/dlami/nvme/svd/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=1 BATCH=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_MPS_PIPE_DIRECTORY=$HOME/svd/tmp/mps CUDA_MPS_LOG_DIRECTORY=$HOME/svd/tmp/mpslog; M=envs/main/bin/python
S=aasist,xlsr300-frozen,w2vS-da,w2vS-nda,w2vL-da,w2vL-nda,mms300-da,mms300-nda; G=mms1b-da,mms1b-nda,xlsr1b-da,xlsr1b-nda,xlsr2b-da,xlsr2b-nda
again() { for i in 1 2 3 4 5 6 7 8; do "$@" && return 0; sleep 6; done; return 1; }
again $M score.py $G > log/late1 2>&1 && touch done/late_big
WIN=win_inh OUT=score_inh again $M score.py $S,$G > log/late2 2>&1 && touch done/late_inh
echo end >> log/late2; touch done/late_end
