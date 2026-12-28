"""Exploratory: clips shorter than the 4.04 s window are repeated to fill it. Do the main numbers hold on sentences where all four versions fill it? Writes results/window.json"""
import json, csv, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; SY = ["chatterbox", "f5", "qwen"]; CL = ["genuine"] + SY; D = json.load(open(R / "results/test.json"))["det"]; out = {}
rows = [r for r in csv.DictReader(open(R / "manifest.csv")) if r["role"] == "target"]; rows.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"])); Q = {(q["uid"], q["cls"]): q for q in map(json.loads, open(R / "cache/box/qc.jsonl"))}
for s in ("test", "vctk"):
    T = [r for r in rows if r["split"] == s]; q = np.array([[Q[r["uid"], c]["dur"] for c in CL] for r in T]); w = np.array([[Q[r["uid"], c]["wer"] for c in CL] for r in T])
    keep = ((w[:, 1:] - w[:, :1] <= .3) & (q[:, 1:] / q[:, :1] >= .5) & (q[:, 1:] / q[:, :1] <= 2)).all(1); full = keep & (q >= 4.04).all(1); o = out[s] = dict(short={c: float((q[keep, i] < 4.04).mean()) for i, c in enumerate(CL)}, n=[int(keep.sum()), int(full.sum())])
    for tag, m in (("kept", keep), ("full", full)):
        f = lambda d, c, k: (np.load(R / f"cache/box/score/{d}/{s}__{c}__{k}.npy")[m] > D[d]["threshold"]).mean(); A = [d for d in D if d.endswith("-da")]
        o[tag] = {k: dict(fa=float(np.mean([f(d, "genuine", k) for d in A])), miss=float(1 - np.mean([f(d, c, k) for d in A for c in SY]))) for k in ("clean", "mp3", "phone", "room")}
for s in ("test", "vctk"):
    T = [r for r in rows if r["split"] == s]; q = np.array([[Q[r["uid"], c]["dur"] for c in CL] for r in T]); w = np.array([[Q[r["uid"], c]["wer"] for c in CL] for r in T]); keep = ((w[:, 1:] - w[:, :1] <= .3) & (q[:, 1:] / q[:, :1] >= .5) & (q[:, 1:] / q[:, :1] <= 2)).all(1)
    A = [d for d in D if d.endswith("-da")]; out[s]["genuine_fa"] = {t: [int((keep & m).sum())] + [float((np.load(R / f"cache/box/score/{d}/{s}__genuine__clean.npy")[keep & m] > D[d]["threshold"]).mean()) for d in A] for t, m in (("short", q[:, 0] < 4.04), ("long", q[:, 0] >= 4.04)) if (keep & m).any()}
json.dump(out, open(R / "results/window.json", "w"), indent=1); print(json.dumps(out))
