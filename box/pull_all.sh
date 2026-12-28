#!/bin/bash
# Pull every score. Refuses to run before the protocol and code are frozen.
cd "$(dirname "$0")/.."; [ -f results/freeze.json ] || { echo "not frozen"; exit 1; }
box/g.sh 'cd ~/svd && tar cf tmp/all.tar $(find score feat score_inh train -type f \( -name "*.npy" -o -name "*.npz" \) -newermt "'"${1:-2000-01-01}"'") qc.jsonl log && ls -la tmp/all.tar' && box/g.sh pull svd/tmp/all.tar /tmp/all.tar && tar xf /tmp/all.tar -C cache/box && tar tf /tmp/all.tar | wc -l
