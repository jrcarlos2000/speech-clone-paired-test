#!/bin/bash
# From the VM. usage: go.sh start     after gpu.py start: two-hour stop, data, software, cloning and rendering. Scores nothing.
#                     go.sh release   after results/freeze2.json is published: lets scoring and training begin.
set -e; cd ~/synthvoice-detect/study; G=box/g.sh
if [ "$1" = start ]; then
  for i in $(seq 12); do $G true 2>/dev/null && break; sleep 6; done
  $G 'M=$(( 118 - ($(date +%s) - $(date -d "$(uptime -s)" +%s))/60 )); sudo shutdown -h +$M "synthvoice 2 h cap" 2>&1 | tail -1; sudo mkdir -p /opt/dlami/nvme/svd && sudo chown ubuntu /opt/dlami/nvme/svd && ln -sfn /opt/dlami/nvme/svd ~/svd && mkdir -p ~/svd/{done,log,models,win1,ir,rirs,level,trwin}'
  S=$(mktemp -d); cp box/*.py $S/; cp x2/*.py x2/box.sh x2/train.sh box/setup.sh box/weights.sh $S/; rm -f $S/fake.py $S/analysis.py $S/freeze.py $S/fetch_*.py; $G push $S/ '~/svd/'
  $G push cache/x2/root/manifest.csv '~/svd/'; for d in genuine refs rirs level; do $G push cache/x2/root/$d/ "~/svd/$d/"; done; $G push cache/x2/replay/ir/ '~/svd/ir/'; $G push cache/models/aasist '~/svd/models/'
  $G 'cd ~/svd; (nohup setsid bash box.sh > log/box 2>&1 < /dev/null &); sleep 1'; $G push cache/x2/win1/ '~/svd/win1/'; $G push cache/x2/train/win/ '~/svd/trwin/'
else
  test -f results/freeze2.json; $G 'touch ~/svd/done/frozen; ls ~/svd/done'
fi
