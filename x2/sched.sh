#!/bin/bash
# Replaces the scoring lanes of box.sh and train.sh after they ran out of GPU memory beside the cloning systems. Every job waits for free memory; cloning always goes first. usage: sched.sh <deadline for new training runs, unix time>
cd ~/svd; S=/opt/dlami/nvme/svd; export HF_HOME=$S/hf TMPDIR=$S/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_MPS_PIPE_DIRECTORY=$S/tmp/mps CUDA_MPS_LOG_DIRECTORY=$S/tmp/mpslog DEADLINE=$1; M=envs/main/bin/python
wf() { until [ -e "$1" ]; do sleep 2; done; }; free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
gens() { [ -e done/gen_qwen ] && [ -e done/gen_chatterbox ]; }                       # both big cloning systems finished
need() { until [ $(free) -gt $1 ]; do sleep 4; done; }
sc() { local d=$1 w=$2 mb=$3 b=8; [ -d $w ] || return; gens && b=32; for k in 1 2 3 4 5 6 7 8; do need $mb; WIN=$w BATCH=$b $M score.py $d >> log/sched_$d 2>&1 && return; b=8; sleep 6; done; echo "GAVE UP $d $w" >> log/sched_fail; }
lane() { local n=$1 mb=$2; shift 2; for d in "$@"; do sc $d win1 $mb; sc $d win $mb; done; for c in genuine f5 chatterbox qwen; do wf done/render_ears_$c; done; for d in "$@"; do sc $d win $mb; done; wf done/win3ready; for d in "$@"; do sc $d win3 $mb; done; touch done/s_$n; }
lane small 5000 xlsr300-frozen w2vS-da w2vL-da mms300-da aasist w2vS-nda w2vL-nda mms300-nda &
( sleep 20; lane mid 9000 xlsr1b-da mms1b-da xlsr1b-nda mms1b-nda ) &
( until gens; do sleep 3; done; lane big 13000 xlsr2b-da xlsr2b-nda ) &
( wf done/gen_chatterbox; for a in $(seq 12); do need 13000; $M train_rooms.py 0 2 >> log/rooms0 2>&1 && break; sleep 10; done; touch done/rooms_0 ) &
( until gens; do sleep 3; done; sleep 60; for a in $(seq 12); do need 13000; $M train_rooms.py 1 2 >> log/rooms1 2>&1 && break; sleep 10; done; touch done/rooms_1 ) &
wait; touch done/laneA done/laneB done/rooms done/sched; echo SCHED_DONE
