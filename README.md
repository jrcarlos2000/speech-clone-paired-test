# The voice or the recording chain? Code and results

Paired test of speech-clone detectors: the same speakers and sentences, genuine and cloned by three systems, through the same recording chains.
The paper is `paper/main.pdf`, [doi:10.5281/zenodo.25719846](https://doi.org/10.5281/zenodo.25719846). The plan is `PROTOCOL.md`; its hash and the code hashes are in `results/freeze.json`.
A second experiment (anechoic speech, really played clips, networks trained with rooms) has its own plan, `PROTOCOL-2.md`, stored as the time-stamped release `plan-2` before scoring (the repository was private then), and an amendment, `PROTOCOL-2-AMENDMENT.md`. Its code and notes are in `x2/`.

| Path | What |
|---|---|
| `manifest.csv` | every reference and target sentence, by split |
| `box/` | GPU side: clone generation, chains, scoring, quality control, training |
| `src/analysis.py` | all statistics. `test` and `vctk` refuse to run if the protocol or code changed after the freeze |
| `src/test_stats.py` | checks the fast speaker bootstrap against direct re-indexing |
| `src/remedy.py`, `src/rooms_dose.py`, `src/window_check.py`, `src/fulllen.py`, `src/shift.py`, `src/shift_vctk.py`, `src/matched_fa.py` | exploratory, written after the test scores were opened: linear probe with and without rooms, room strength, short clips, whole clips, score shifts |
| `src/itw_eval.py` | check of the re-implemented detectors against published error rates |
| `src/figures.py`, `src/tables.py`, `src/macros.py` | figures, tables and every number quoted in the text, from `results/*.json` |
| `reviews/` | earlier protocol versions, and two reviews by other AI models: `protocol-agy.md` (plan) and `code-codex.md` (code) |
| `src/gen_chatterbox.py`, `src/gen_f5.py`, `src/detectors.py`, `src/render.py`, `src/score.py` | first trials on a laptop, not used for any result; the scripts that made the clones and scores are in `box/` |
| `cache/box/`, `cache/x2/` | scores, features and quality checks pulled from the GPU, first and second experiment |
| `x2/` | second experiment: data, rendering, training, analysis, figure |

## Rebuild from the scores (minutes, no GPU)
`REPRODUCE.md` covers all levels, from this one to new clones. The scores are in the repository. The XLS-R features (1 GB), which the linear probes need, are release assets.
```
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
gh release download features-v1 && tar xf xlsr300-frozen.tar -C cache/box/score
gh release download features-v2 && tar xf xlsr300-frozen-x2.tar -C cache/x2/score
mkdir -p cache/x2/root && cp manifest2.csv cache/x2/root/manifest.csv && python x2/fetch_ir.py
python src/test_stats.py
python src/analysis.py dev; python src/analysis.py test; python src/analysis.py test --no-exclusions; python src/analysis.py vctk
python src/itw_eval.py; python src/remedy.py; python src/remedy.py --full; python src/rooms_dose.py; python src/window_check.py; python src/fulllen.py; python src/shift.py; python src/shift_vctk.py; python src/matched_fa.py
python x2/analysis.py; python x2/colour_analysis.py; python x2/controls_analysis.py
python src/macros.py results paper; python src/tables.py results paper; python src/figures.py results/test.json paper/figs; python x2/figure.py results/x2.json results/x2_colour.json results/test.json paper/figs
cd paper && tectonic main.tex
```

## Rebuild the scores (one 48 GB GPU, about 3 hours; second experiment: 2 more, see `x2/README.md`)
`box/setup.sh` and `box/weights.sh` build the environments, `box/run.sh` generates, `box/phase2.sh` renders, scores and trains.
On one GPU that ran out of memory, so the run was finished with `phase3.sh`, `trx.sh`, `late.sh`, `swap.sh` and `swap2.sh`. They change the order of the jobs, not the jobs. `full.sh` and `full_room.py` score whole clips.
LibriSpeech comes from OpenSLR 12; `src/fetch_vctk.py` gets the VCTK sentences.

The scripts that copy files to and from the GPU machine call `box/g.sh`, a small ssh and rsync helper that is specific to our machine and not included.

**Read the shell scripts before you run them.** They are kept as they ran on our rented machine. `x2/go.sh` sets a timed shutdown and changes the owner of a folder, `box/run.sh` and `x2/box.sh` keep the machine awake, and `box/setup.sh` installs `uv` with a script from the internet. Several expect the folder `~/synthvoice-detect/study`. Model weights and data sets are downloaded without a checksum, mostly in their current version.

## Sources and their licences
Our code is under the MIT licence, the paper and our results under CC BY 4.0. `LICENSE-DATA.md` has the list by part.
Audio is not redistributed. Sentence lists, transcripts, metadata, scores and features derived from these sources keep the conditions of the source.

| Source | Used for | Licence |
|---|---|---|
| LibriSpeech | genuine speech, first experiment | CC BY 4.0 |
| VCTK | studio control (sentence texts in `manifest.csv`, read from the copy `sanchit-gandhi/vctk`) | CC BY 4.0 |
| EARS | genuine speech, second experiment (transcripts in `manifest2.csv`) | CC BY-NC 4.0 |
| ReplayDF | played clips and impulse responses (metadata in `cache/x2/replay/`) | CC BY-NC 4.0 or CC BY-NC-SA 4.0, see `LICENSE-DATA.md` |
| MIT impulse response survey, In-the-Wild, M-AILABS | rooms, detector check, unplayed originals | see the project pages |
| Chatterbox / Qwen3-TTS / F5-TTS weights | clones | MIT / Apache 2.0 / CC BY-NC 4.0 |
| AntiDeepfake weights | detectors | CC BY-NC-SA 4.0 |
| XLS-R-300M | features, fine-tuning | Apache 2.0 |
