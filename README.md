# The voice or the recording chain? Code and results

Paired test of speech-clone detectors: the same speakers and sentences, genuine and cloned by three systems, through the same recording chains.
The paper is `paper/main.pdf`. The plan is `PROTOCOL.md`; its hash and the code hashes are in `results/freeze.json`.

| Path | What |
|---|---|
| `manifest.csv` | every reference and target sentence, by split |
| `box/` | GPU side: clone generation, chains, scoring, quality control, training |
| `src/analysis.py` | all statistics. `test` and `vctk` refuse to run if the protocol or code changed after the freeze |
| `src/test_stats.py` | checks the fast speaker bootstrap against direct re-indexing |
| `src/remedy.py`, `src/rooms_dose.py`, `src/window_check.py`, `src/fulllen.py`, `src/shift.py`, `src/shift_vctk.py`, `src/matched_fa.py` | exploratory, written after the test scores were opened: linear probe with and without rooms, room strength, short clips, whole clips, score shifts |
| `src/itw_eval.py` | check of the re-implemented detectors against published error rates |
| `src/figures.py`, `src/tables.py`, `src/macros.py` | figures, tables and every number quoted in the text, from `results/*.json` |
| `reviews/` | earlier protocol versions and the reviews of protocol, code and draft |
| `cache/box/` | scores, features and quality checks pulled from the GPU |

## Rebuild from the scores (minutes, no GPU)
The scores are in the repository. The XLS-R features (500 MB), which the linear probes need, are a release asset.
```
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
gh release download features-v1 && tar xf xlsr300-frozen.tar -C cache/box/score
python src/test_stats.py
python src/analysis.py dev; python src/analysis.py test; python src/analysis.py test --no-exclusions; python src/analysis.py vctk
python src/itw_eval.py; python src/remedy.py; python src/remedy.py --full; python src/rooms_dose.py; python src/window_check.py; python src/fulllen.py; python src/shift.py; python src/shift_vctk.py; python src/matched_fa.py
python src/macros.py results paper; python src/tables.py results paper; python src/figures.py results/test.json paper/figs
cd paper && tectonic main.tex
```

## Rebuild the scores (one 48 GB GPU, about 3 hours)
`box/setup.sh` and `box/weights.sh` build the environments, `box/run.sh` generates, `box/phase2.sh` renders, scores and trains.
On one GPU that ran out of memory, so the run was finished with `phase3.sh`, `trx.sh`, `late.sh`, `swap.sh` and `swap2.sh`. They change the order of the jobs, not the jobs. `full.sh` and `full_room.py` score whole clips.
LibriSpeech comes from OpenSLR 12; `src/fetch_vctk.py` gets the VCTK sentences.

The scripts that copy files to and from the GPU machine call `box/g.sh`, a small ssh and rsync helper that is specific to our machine and not included.

Audio is not redistributed. AntiDeepfake weights are CC-BY-NC-SA 4.0 (research use).
