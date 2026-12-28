#!/bin/bash
# On the VM, before the GPU starts: sentence list, genuine EARS windows, and one folder with everything that can be scored without clones.
cd ~/synthvoice-detect/study; export SVD=$PWD/cache/x2/root PY=.venv/bin/python OPENBLAS_NUM_THREADS=1; set -e
$PY x2/make_manifest.py cache/x2/ears $SVD        # genuine EARS clips are rendered on the GPU box, with their clones, by the same ffmpeg
mkdir -p cache/x2/win1; $PY - <<'P'
import json,numpy as np,csv,sys,os,soundfile as sf; sys.path.insert(0,'box'); import chains as C
O='cache/x2/win1/'; r=json.load(open('cache/x2/replay/rows.json')); a=np.load('cache/x2/replay/replay.npy',mmap_mode='r'); assert len(a)==len(r)==8800; np.save(O+'replay__all__played.npy',a)
z=[np.load(f'cache/x2/replay/orig_{p}.npz') for p in ('en_US','en_UK')]; n=np.concatenate([q['names'] for q in z]); w=np.concatenate([q['win'] for q in z]); json.dump(dict(names=n.tolist(),dur=np.concatenate([q['dur'] for q in z]).tolist()),open('cache/x2/replay/orig_names.json','w')); np.save(O+'replay__orig__clean.npy',w)
R=[x for x in csv.DictReader(open('manifest.csv')) if x['role']=='target' and x['split']=='dev']; R.sort(key=lambda x:(int(x['speaker']),x['uid']))
def win(x): N=64600; x=np.tile(x,N//len(x)+1) if len(x)<N else x; s=(len(x)-N)//2; return x[s:s+N]
np.save(O+'check__genuine__clean.npy',np.stack([(np.clip(win(C.level(*sf.read(x['path'],dtype='float32'))),-1,1)*32767).astype(np.int16) for x in R])); print('originals',len(n),'dev check',len(R))
P
for f in $SVD/win/test__*.npy; do ln -f $f cache/x2/win1/; done; ls cache/x2/win1 | wc -l; du -sh cache/x2/win1; echo PREP_DONE
