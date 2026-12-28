# Second experiment

Plan: `../PROTOCOL-2.md`. Order of work:
1. `fetch_ears.py`, `fetch_read.py`, `transcribe.py`, `fetch_replay.py`, `fetch_originals.py`: genuine speech, transcripts, really played clips and their unplayed originals.
2. `prep.sh`: sentence list and everything that can be rendered without clones. `freeze.py`: hashes, before any score exists.
3. `go.sh` and `box.sh`: cloning, rendering, scoring and quality checks on one GPU. `pull.sh` copies results back.
4. `analysis.py` writes `../results/x2.json`; `figure.py` draws the figure. `fake.py` makes simulated scores to test the analysis.
5. `../PROTOCOL-2-AMENDMENT.md` and `colour.py`: the published impulse responses lack the upper band; a chain measured from the recordings themselves.

## What differed from the plan while running
- The GPU machine has four processor cores, too few to render EARS beside the cloning. All four versions of every EARS sentence were therefore rendered on the other machine (`render.py` unchanged), still genuine and cloned speech together, with one build of ffmpeg (6.1.1; the first experiment used 4.4.2). This was decided before any EARS clip was scored.
- While the cloning systems held most of the GPU memory, part of the scoring ran in batches of 8 instead of 64. Batch size only changes rounding.
- `box.sh`'s scoring lanes and `train.sh` ran out of GPU memory beside the cloning systems and brought two of them down. They were replaced during the run by `sched.sh`, in which every job waits for free memory. Commands, models and data are the same.
