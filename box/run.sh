#!/bin/bash
# Orchestrates everything so the GPU is never waiting. Phase 1 generation + CPU rendering; phase 2 scoring + training overlap.
cd ~/svd; M=envs/main/bin/python; X=~/cbx-venv/bin/python; export SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
( while [ ! -f done/ALL ]; do sudo touch /var/run/keepalive; sleep 300; done ) &
wf() { until [ -e "$1" ]; do sleep 2; done; }
nohup ./setup.sh > log/setup 2>&1 &  nohup ./weights.sh > log/weights 2>&1 &
G=""; for i in 1 2 3; do $X gen_chatterbox.py > log/cbx$i 2>&1 & G="$G $!"; sleep 12; done
( wf done/env_f5; envs/f5/bin/python gen_f5.py > log/f5 2>&1 ) & G="$G $!"
( wf done/env_qwen; B=24 envs/qwen/bin/python gen_qwen.py > log/qwen 2>&1 ) & G="$G $!"
( wf done/env_main; for c in genuine f5 qwen chatterbox; do nice -n 10 $M render.py $c 3 > log/render_$c 2>&1; done ) & R=$!
wait $G; touch done/gen
( wf done/render_genuine; wf done/render_chatterbox; wf done/render_f5; wf done/render_qwen; $M neural.py encodec > log/encodec 2>&1 & envs/f5/bin/python neural.py vocos > log/vocos 2>&1 & $X neural.py perth > log/perth 2>&1 & $M qc.py > log/qc 2>&1 & wait ) ; touch done/neural
wf models/xls-r-2b-anti-deepfake-nda/ok
$M score.py aasist,xlsr300-frozen,w2vS-da,w2vS-nda,w2vL-da,w2vL-nda,mms300-da,mms300-nda > log/score1 2>&1 &
$M score.py mms1b-da,mms1b-nda,xlsr1b-da,xlsr1b-nda,xlsr2b-da,xlsr2b-nda > log/score2 2>&1 &
for i in 0 1; do $M train.py aasist $i 2 > log/tr_aasist$i 2>&1 & done
$M train.py xlsr 0 1 > log/tr_xlsr0 2>&1 &
wait $(jobs -p | tail -n 5); touch done/ALL; echo ALL_DONE
