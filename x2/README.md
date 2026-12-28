# Second experiment

Plan: `../PROTOCOL-2.md`. Order of work:
1. `fetch_ears.py`, `fetch_read.py`, `transcribe.py`, `fetch_replay.py`, `fetch_originals.py`: genuine speech, transcripts, really played clips and their unplayed originals.
2. `prep.sh`: sentence list and everything that can be rendered without clones. `freeze.py`: hashes, before any score exists.
3. `go.sh` and `box.sh`: cloning, rendering, scoring and quality checks on one GPU. `pull.sh` copies results back.
4. `analysis.py` writes `../results/x2.json`; `figure.py` draws the figure. `fake.py` makes simulated scores to test the analysis.
5. `../PROTOCOL-2-AMENDMENT.md` and `colour.py`: the published impulse responses lack the upper band; a chain measured from the recordings themselves. `colour_analysis.py` writes `../results/x2_colour.json`.
6. `controls.py`, `controls_analysis.py`: written after the first EARS scores showed that most clean genuine EARS speech is flagged at the LibriSpeech threshold. They test our own high-pass filter and the silent background as causes. Exploratory, `../results/x2_controls.json`.

## What differed from the plan while running
- The GPU machine has four processor cores, too few to render EARS beside the cloning. All four versions of every EARS sentence were therefore rendered on the other machine (`render.py` unchanged), still genuine and cloned speech together, with one build of ffmpeg (6.1.1; the first experiment used 4.4.2). This was decided before any EARS clip was scored.
- While the cloning systems held most of the GPU memory, part of the scoring ran in batches of 8 or 32 instead of 64. Scores are computed in 16-bit precision, so the batch size changes the rounding. For one detector (`mms300-da`) that was enough to fail the reproduction check of the plan (correlation 0.9936 with the first experiment's scores, 0.995 required). With batches of 64 it is 0.9995, so all windows of this detector were scored again with 64 (`ops/re64.sh`). This was found when the analysis refused to start, before it had computed anything. The other twelve detectors passed.
- `box.sh`'s scoring lanes and `train.sh` ran out of GPU memory beside the cloning systems and brought two of them down. They were replaced during the run by `sched.sh`, in which every job waits for free memory. Commands, models and data are the same.
- The transcription check ran after the small detectors instead of beside them, for the same reason. The second training process was started by hand with a lower memory limit, and a third one took the held-out runs of seed 0 from the far end of the list. `train_rooms.py` is unchanged; seeds and data order do not depend on the process.
- Of the block with one cloning system held out, one seed ran for all twelve combinations (the plan said up to two). `ops/rooms3.sh` finished it at the end of the rented time.
