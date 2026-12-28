#!/bin/bash
# Second experiment on the GPU box. Cloning, rendering and scoring overlap so the GPU does not wait. Everything lives on the scratch disk (~/svd -> /opt/dlami/nvme/svd).
cd ~/svd; S=/opt/dlami/nvme/svd; mkdir -p done log models envs hf/hub uvc tmp/mps tmp/mpslog score; export HF_HOME=$S/hf UV_CACHE_DIR=$S/uvc TMPDIR=$S/tmp SVD=$HOME/svd SVD_MODELS=$HOME/svd/models HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_MPS_PIPE_DIRECTORY=$S/tmp/mps CUDA_MPS_LOG_DIRECTORY=$S/tmp/mpslog; pgrep -x nvidia-cuda-mps >/dev/null || nvidia-cuda-mps-control -d; M=envs/main/bin/python; X=~/cbx-venv/bin/python
for r in ~/.cache/huggingface/hub/models--ResembleAI--chatterbox*; do ln -sfn $r hf/hub/$(basename $r); done
( while [ ! -f done/ALL ]; do sudo touch /var/run/keepalive; sleep 300; done ) &
wf() { until [ -e "$1" ]; do sleep 2; done; }; again() { for i in 1 2 3 4 5 6; do "$@" && return 0; sleep 8; done; echo "GAVE UP $*"; return 1; }
[ -e done/setup_started ] || { touch done/setup_started; bash setup.sh > log/setup 2>&1 & bash weights.sh > log/weights 2>&1 & }
want=$(($(grep -c ",target," manifest.csv)))
# a crashed generator leaves locks without audio: once all workers of that system have ended, clear them and start again until every clip exists
gen() { local s=$1 k=$2; shift 2; for a in 1 2 3 4 5; do for i in $(seq $k); do ( sleep $((i * 5 - 5)); "$@" >> log/gen_$s$i 2>&1 ) & done; wait; n=$(ls clones/$s/*.wav 2>/dev/null | grep -vc tmp); [ "$n" -ge "$want" ] && { touch done/gen_$s; return 0; }
  echo "$s attempt $a: $n of $want" >> log/gen_retry; for l in clones/$s/*.lock; do [ -f "${l%.lock}.wav" ] || rm -f "$l"; done; sleep 5; done; echo "GAVE UP $s" >> log/gen_retry; }
( B=24 gen chatterbox 1 $X gen_chatterbox_b.py ) &
( wf done/env_qwen; B=24 gen qwen 1 envs/qwen/bin/python gen_qwen.py ) &
( wf done/env_f5; gen f5 2 envs/f5/bin/python gen_f5.py ) &
for c in genuine qwen chatterbox f5; do ( wf done/env_main; again nice -n 10 $M render.py ears $c 2 > log/render_$c 2>&1 ) & done
model() { case $1 in aasist|xlsr300-frozen) ;; *) n=$(python3 -c "import sys;k,v=sys.argv[1].split('-');print({'w2vS':'wav2vec-small','w2vL':'wav2vec-large','mms300':'mms-300m','mms1b':'mms-1b','xlsr1b':'xls-r-1b','xlsr2b':'xls-r-2b'}[k]+'-anti-deepfake'+('-nda' if v=='nda' else ''))" $1); wf models/$n/ok;; esac; }
# the two 2B models wait until the generators are gone, because loading one needs about 17 GB of memory
lane() { wf done/frozen; wf done/env_main; wf done/win1; for d in "${@:2}"; do case $d in xlsr2b*) continue;; esac; model $d; WIN=win1 again $M score.py $d >> log/score_$1 2>&1; done; for c in genuine qwen chatterbox f5; do wf done/render_ears_$c; done; for d in "${@:2}"; do model $d; WIN=win1 again $M score.py $d >> log/score_$1 2>&1; again $M score.py $d >> log/score_$1 2>&1; done; touch done/lane$1; }
lane A xlsr300-frozen aasist w2vS-da w2vL-da mms300-da w2vS-nda w2vL-nda mms300-nda & lane B xlsr2b-da xlsr1b-da mms1b-da xlsr1b-nda mms1b-nda xlsr2b-nda &
( for c in genuine qwen chatterbox f5; do wf done/render_ears_$c; done; again $M qc_b.py > log/qc 2>&1; touch done/qc ) &
wf done/laneA; wf done/laneB; wf done/qc; touch done/ALL; echo ALL_DONE
