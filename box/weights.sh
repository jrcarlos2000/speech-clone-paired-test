#!/bin/bash
cd ~/svd/models; B=https://huggingface.co/nii-yamagishilab
for r in wav2vec-small wav2vec-large mms-300m mms-1b xls-r-1b xls-r-2b; do for v in "" -nda; do n=$r-anti-deepfake$v; mkdir -p $n; ( [ -f $n/ok ] || (curl -fsL --retry 5 -o $n/model.safetensors $B/$n/resolve/main/model.safetensors && touch $n/ok) ) & done; wait; done; echo WEIGHTS_DONE
