#!/bin/bash
# Pull development-split files only. Test and VCTK files stay on the GPU box until results/freeze.json exists.
cd "$(dirname "$0")/.."; box/g.sh 'cd ~/svd && tar cf tmp/dev.tar $(find score feat -name "dev__*.npy") $(ls qc.jsonl 2>/dev/null)' && box/g.sh pull svd/tmp/dev.tar /tmp/dev.tar
bad=$(tar tf /tmp/dev.tar | grep -v "/dev__" | grep -vc "^qc.jsonl$"); [ "$bad" = 0 ] || { echo "non-dev files in archive"; exit 1; }
tar xf /tmp/dev.tar -C cache/box; tar tf /tmp/dev.tar | wc -l
