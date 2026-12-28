#!/bin/bash
# transcribe while the download is still running; two workers, three threads each, lowest priority
cd ~/synthvoice-detect/study
until grep -q EARS_DONE cache/x2/log/ears; do sleep 3; done
for k in 0 1; do nice -n 17 cache/x2/venv/bin/python x2/transcribe.py cache/x2/ears medium.en 3 $k/2 > cache/x2/log/tr$k 2>&1 & done; wait; echo TR_ALL_DONE >> cache/x2/log/tr0
