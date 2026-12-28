#!/bin/bash
# Rendering starts now at low priority; scoring, quality control and training start as soon as their inputs exist.
cd ~/svd; export HF_HOME=/opt/dlami/nvme/svd/hf TMPDIR=/opt/dlami/nvme/svd/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUDA_MPS_PIPE_DIRECTORY=$HOME/svd/tmp/mps CUDA_MPS_LOG_DIRECTORY=$HOME/svd/tmp/mpslog; M=envs/main/bin/python; X=~/cbx-venv/bin/python
wf() { until [ -e "$1" ]; do sleep 2; done; }; mkdir -p done
( until grep -q "^exit" log/cbxb; do sleep 2; done; touch done/cbxb; envs/f5/bin/python gen_f5.py > log/f5b 2>&1 ) &
( nice -n 15 $M render.py genuine 2 > log/render_genuine 2>&1; nice -n 15 $M render.py qwen 2 > log/render_qwen 2>&1 ) &
( wf done/cbxb; nice -n 15 $M render.py chatterbox 2 > log/render_chatterbox 2>&1; nice -n 15 $M render.py f5 3 > log/render_f5 2>&1 ) &
wf done/render_genuine; wf done/render_qwen; wf done/render_chatterbox; wf done/render_f5
( $M neural.py encodec > log/encodec 2>&1; $X neural.py perth > log/perth 2>&1 ) & N1=$!
envs/f5/bin/python neural.py vocos > log/vocos 2>&1 & N2=$!
$M qc.py > log/qc 2>&1 &  Q=$!
$M train.py aasist 0 2 > log/tr_aasist0 2>&1 & T1=$!;  $M train.py xlsr 0 1 > log/tr_xlsr0 2>&1 & T2=$!
S=aasist,xlsr300-frozen,w2vS-da,w2vS-nda,w2vL-da,w2vL-nda,mms300-da,mms300-nda; G=mms1b-da,mms1b-nda,xlsr1b-da,xlsr1b-nda,xlsr2b-da,xlsr2b-nda
$M score.py $S > log/score1 2>&1; wait $N1 $N2; $M score.py $S >> log/score1 2>&1; WIN=win_inh OUT=score_inh $M score.py $S > log/score_inh 2>&1; touch done/score_small
$M train.py aasist 1 2 > log/tr_aasist1 2>&1 & T3=$!
$M score.py $G > log/score2 2>&1; WIN=win_inh OUT=score_inh $M score.py $G >> log/score_inh 2>&1; touch done/score_big
wait $Q $T1 $T2 $T3; touch done/ALL; echo ALL_DONE
