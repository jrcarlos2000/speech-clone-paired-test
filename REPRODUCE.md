# How to reproduce

Four levels, from cheap to expensive. Run everything from this folder. Python 3.11; the paper needs [Tectonic](https://tectonic-typesetting.github.io) 0.17.0.

| Level | What you get | Needs | Time |
|---|---|---|---|
| 1 | every number, table, figure and the PDF, from the stored scores | 2 GB disk | about 30 minutes, no GPU |
| 2 | the genuine audio and the detector weights | 40 GB of downloads | hours |
| 3 | the processed 4-second windows that the detectors heard | level 2 and the clones | about 2 hours on 8 cores |
| 4 | the clones and all scores | one 48 GB GPU | about 5 hours |

## 1. Paper from the stored scores
```
python3.11 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
gh release download features-v1 && tar xf xlsr300-frozen.tar -C cache/box/score && rm xlsr300-frozen.tar
gh release download features-v2 && tar xf xlsr300-frozen-x2.tar -C cache/x2/score && rm xlsr300-frozen-x2.tar
python x2/fetch_ir.py && cp manifest2.csv cache/x2/root/manifest.csv
```
Then run the analysis commands in `README.md` ("Rebuild from the scores"). The random seeds are fixed, so on 8 cores every value comes out the same (three files may list their entries in another order).

Do not limit the number of threads (`OPENBLAS_NUM_THREADS`) for `x2/analysis.py`. The solver of the trained probe stops at a slightly different point with another thread count or another processor. With 2 threads instead of 8, 81 of the 4,177 values in `results/x2.json` moved, by at most 0.003, all of them probe results. In the paper that changes one bound in one table (25 becomes 24) and no conclusion.

SHA-256 of the feature archives: `e4b30a935e438fda0567d3ef9fdf55ce8e4bc171666c31c8ec26b5579759dc65` (v1), `0560c31a3e9b912dd2601ef8ab72ca33c588a15e2fea4ca588d91511cbb8ea19` (v2).

## 2. Genuine audio and weights
Rendering also needs ffmpeg on the path: 4.4.2 rendered the first experiment, 6.1.1 the second. Another version changes MP3 and Opus clips slightly.
```
mkdir -p cache/librispeech cache/models/aasist cache/x2/{ears,replay,root,train/win,log}
for s in dev-clean dev-other test-clean test-other; do curl -L https://www.openslr.org/resources/12/$s.tar.gz | tar xz -C cache/librispeech; done
python src/fetch_vctk.py                                            # rewrites manifest.csv: check with `git diff manifest.csv`
curl -fL -o cache/x2/rirs.zip https://mcdermottlab.mit.edu/Reverb/IRMAudio/Audio.zip && unzip -j cache/x2/rirs.zip '*.wav' -x '__MACOSX/*' -d cache/x2/root/rirs
python -I x2/fetch_ears.py cache/x2/ears && python x2/fetch_read.py cache/x2/ears
python x2/fetch_replay.py cache/x2/replay/rows.json cache/x2/replay
for p in en_US en_UK; do python x2/fetch_originals.py $p cache/x2/replay/rows.json cache/x2/replay; done
```
The mirror https://openslr.trmal.net also serves LibriSpeech. Detector weights: `box/weights.sh` (AntiDeepfake, `nii-yamagishilab` on Hugging Face) and `models/weights/AASIST.pth` from https://github.com/clovaai/aasist.
EARS transcripts are part of `manifest2.csv`; `x2/transcribe.py` (faster-whisper 1.2.1, model `medium.en`) made them. `x2/make_manifest.py cache/x2/ears cache/x2/root` cuts the clips.

## 3. Windows
Needs the clones in `cache/box/clones/<system>/` and `cache/x2/clones/<system>/` (level 4, or the authors' archive).
```
export OPENBLAS_NUM_THREADS=1 TEST_AUDIO=$PWD TEST_MANIFEST=$PWD/manifest.csv; ln -sfn ../clones cache/x2/root/clones
for d in rirs ir; do ln -sfn ../root/$d cache/x2/train/$d; done
for c in genuine chatterbox f5 qwen; do
  SVD=$PWD/cache/x2/root  python x2/render.py ears $c 4             # EARS through the everyday chains
  SVD=$PWD/cache/x2/root  python x2/render.py test $c 4             # LibriSpeech test sentences through the ReplayDF responses
  SVD=$PWD/cache/x2/train python x2/render.py dev $c 4              # training audio for the networks
done
SVD=$PWD/cache/x2/train python x2/render_clean.py ears genuine 4    # test sentences for the networks
bash x2/prep.sh                                                     # collects cache/x2/win1
for c in genuine chatterbox f5 qwen; do SVD=$PWD/cache/x2/train python x2/colour.py test $c 4; done
OUTW=cache/x2/train/win4 SVD=cache/x2/root PYTHONPATH=x2:box python x2/controls.py ears genuine 4
```
Checked on 2026-12-28 before the stored windows were deleted: 265 windows of all kinds, rendered again from the kept audio, equal the originals sample by sample.
The windows of the first experiment are rendered by `box/render.py`, `box/rooms.py` and `box/neural.py` (called in `box/phase2.sh`).

## 4. Clones and scores
First experiment: `box/setup.sh`, `box/weights.sh`, `box/run.sh`, `box/phase2.sh`. Second: `x2/go.sh start`, then `x2/go.sh release`. The scripts expect a machine reached through `box/g.sh`, which is specific to our setup and not included.
`box/setup.sh` does not install Chatterbox. The scripts expect it, with its weights already downloaded, in a Python environment at `~/cbx-venv`.
Speech synthesis samples at random and depends on the GPU and library versions, so new clones will differ in detail from ours. Use a scoring batch size of 64 to match the stored scores closely (`x2/README.md` explains why).

## What is not here
No audio is redistributed. The authors keep the clones, the EARS cuts and the ReplayDF windows in a private archive with checksums.
