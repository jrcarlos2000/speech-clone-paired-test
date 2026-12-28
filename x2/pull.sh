#!/bin/bash
# Copies scores, quality checks, logs and clones back. Safe to run repeatedly.
cd ~/synthvoice-detect/study; G=box/g.sh; mkdir -p cache/x2/score cache/x2/score_rooms cache/x2/boxlog cache/x2/clones; $G pull '~/svd/score/' cache/x2/score/ & $G pull '~/svd/score_rooms/' cache/x2/score_rooms/ & $G pull '~/svd/log/' cache/x2/boxlog/ & $G pull '~/svd/clones/' cache/x2/clones/ & wait; $G pull '~/svd/qc.jsonl' cache/x2/qc.jsonl; ls cache/x2/score | wc -l; du -sh cache/x2/score cache/x2/clones
