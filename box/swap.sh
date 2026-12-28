#!/bin/bash
# The 2B models do not fit beside two training jobs. AASIST keeps training; the 2B models are scored; then XLS-R training resumes with the small scorers.
cd ~/svd; export HF_HOME=/opt/dlami/nvme/svd/hf TMPDIR=/opt/dlami/nvme/svd/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=1 BATCH=32 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_MPS_PIPE_DIRECTORY=$HOME/svd/tmp/mps CUDA_MPS_LOG_DIRECTORY=$HOME/svd/tmp/mpslog; M=envs/main/bin/python
$M score.py xlsr2b-da,xlsr2b-nda > log/swap1 2>&1; touch done/late_big
WIN=win_vx $M score.py xlsr2b-da,xlsr2b-nda,xlsr1b-da,xlsr1b-nda > log/swap2 2>&1
( sleep 45; export BATCH=8; WIN=win_vx $M score.py mms1b-da,mms1b-nda,w2vS-da,w2vL-da,mms300-da,w2vS-nda,w2vL-nda,mms300-nda,aasist > log/swap3 2>&1; touch done/extra
  WIN=win_inh OUT=score_inh $M score.py aasist,w2vS-da,w2vS-nda,w2vL-da,w2vL-nda,mms300-da,mms300-nda,mms1b-da,xlsr1b-da > log/swap4 2>&1; touch done/late_inh ) &
rm -f done/tr_xlsr3; mv log/tr_xlsr0 old/tr_xlsr0.oom; for i in 1 2 3 4 5; do bash trx.sh; grep -q TRAIN_DONE log/tr_xlsr0 && break; rm -f done/tr_xlsr3; cp log/tr_xlsr0 old/tr_xlsr0.try$i; sleep 5; done
