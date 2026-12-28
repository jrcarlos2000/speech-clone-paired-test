#!/bin/bash
# Runs once on the box. Everything stays under ~/svd. Existing folders and model weights are not touched.
cd ~/svd; mkdir -p done log models envs; export PATH=$HOME/.local/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
mk() { uv venv -q --python 3.11 envs/$1 && VIRTUAL_ENV=$PWD/envs/$1 uv pip install -q "${@:2}" && touch done/env_$1 || echo "ENV FAIL $1"; }
I="--index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl"
mk main $I/cu124 torch==2.6.0+cu124 torchaudio==2.6.0+cu124 "numpy<2.3" scipy scikit-learn soundfile librosa soxr safetensors "transformers==4.57.3" faster-whisper jiwer > log/env_main 2>&1 &
mk f5 $I/cu128 torch==2.8.0+cu128 torchaudio==2.8.0+cu128 torchcodec==0.7.0 f5-tts==1.2.1 "transformers<5" > log/env_f5 2>&1 &
mk qwen $I/cu128 torch==2.8.0+cu128 torchaudio==2.8.0+cu128 qwen-tts==0.1.1 > log/env_qwen 2>&1 &
wait; ls done; echo SETUP_DONE
