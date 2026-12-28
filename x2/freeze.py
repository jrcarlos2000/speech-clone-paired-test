"""Hash the protocol, the sentence list and the code of the second experiment. Refuses if any new score exists. Writes results/freeze2.json."""
import hashlib, json, pathlib, datetime
R = pathlib.Path(__file__).resolve().parents[1]; assert not (R / "cache/x2/score").exists() and not (R / "cache/x2/score_rooms").exists(), "scores exist already"
import shutil; shutil.copy(R / "cache/x2/root/manifest.csv", R / "manifest2.csv")
G = ["x2/box.sh", "x2/prep.sh", "x2/go.sh", "x2/train.sh", "x2/fetch_ears.py", "x2/fetch_read.py", "x2/fetch_replay.py", "x2/fetch_originals.py", "x2/transcribe.py"]          # recorded, but may be repaired during the run: they move files and start jobs
F = ["PROTOCOL-2.md", "manifest2.csv", "manifest.csv", "src/stats.py", "box/chains.py", "box/score.py", "box/detectors.py", "box/common.py", "box/gen_qwen.py", "box/gen_f5.py", "box/gen_chatterbox_b.py", "box/qc_b.py"] + ["x2/analysis.py", "x2/ir.py", "x2/hp.py", "x2/render.py", "x2/render_clean.py", "x2/train_rooms.py", "x2/make_manifest.py", "x2/fake.py", "x2/freeze.py"]
sha = lambda L: {f: hashlib.sha256((R / f).read_bytes()).hexdigest() for f in L}; h = sha(F); json.dump(dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), sha256=h, sha256_operations=sha(G)), open(R / "results/freeze2.json", "w"), indent=1); print(len(h), "files hashed")
