# Second experiment

Plan: `../PROTOCOL-2.md`. Order of work:
1. `fetch_ears.py`, `fetch_read.py`, `transcribe.py`, `fetch_replay.py`, `fetch_originals.py`: genuine speech, transcripts, really played clips and their unplayed originals.
2. `prep.sh`: sentence list and everything that can be rendered without clones. `freeze.py`: hashes, before any score exists.
3. `go.sh` and `box.sh`: cloning, rendering, scoring and quality checks on one GPU. `pull.sh` copies results back.
4. `analysis.py` writes `../results/x2.json`; `figure.py` draws the figure. `fake.py` makes simulated scores to test the analysis.
