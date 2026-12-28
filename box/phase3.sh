#!/bin/bash
# Takes over from phase2.sh after it ran out of GPU memory. Lane A scores and checks quality, lane B trains.
cd ~/svd; export HF_HOME=/opt/dlami/nvme/svd/hf TMPDIR=/opt/dlami/nvme/svd/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUDA_MPS_PIPE_DIRECTORY=$HOME/svd/tmp/mps CUDA_MPS_LOG_DIRECTORY=$HOME/svd/tmp/mpslog; M=envs/main/bin/python; X=~/cbx-venv/bin/python
S=aasist,xlsr300-frozen,w2vS-da,w2vS-nda,w2vL-da,w2vL-nda,mms300-da,mms300-nda; G=mms1b-da,mms1b-nda,xlsr1b-da,xlsr1b-nda,xlsr2b-da,xlsr2b-nda
gone() { while pgrep -f "$1" > /dev/null; do sleep 2; done; }
( $M qc.py > log/qc 2>&1; touch done/qc ) &
( $M train.py aasist 0 1 > log/tr_aasist0 2>&1; touch done/tr_aasist ) &
( gone "[s]core.py aasist"; mkdir -p win_f5; for f in win/*__f5__{clean,pipeline,mp3,opus,phone,room}.npy; do ln -sf ../$f win_f5/; done; WIN=win_f5 $M score.py $G > log/score2 2>&1; touch done/score_big_f5
  $M train.py xlsr 0 1 > log/tr_xlsr0 2>&1; touch done/tr_xlsr ) &
( gone "[n]eural.py encodec"; $X neural.py perth > log/perth 2>&1; gone "[n]eural.py"; gone "[r]ooms.py"; gone "[s]core.py"; $M score.py $S >> log/score1 2>&1; $M score.py $G >> log/score2 2>&1
  export WIN=win_inh OUT=score_inh; $M score.py $S,$G > log/score_inh 2>&1; touch done/score_all ) &
wait; touch done/ALL; echo ALL_DONE
