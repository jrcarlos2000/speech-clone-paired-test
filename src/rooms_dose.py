"""Exploratory: share of clones caught against the strength of the measured room each sentence was played in. Uses the frozen thresholds. Writes results/dose.json."""
import json, csv, pathlib, sys, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; B = R / "cache/box/score"; rng = np.random.default_rng(42)
rows = [r for r in csv.DictReader(open(R / "manifest.csv")) if r["role"] == "target"]; rows.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"])); T = [r for r in rows if r["split"] == "test"]
Q = {(q["uid"], q["cls"]): q for q in map(json.loads, open(R / "cache/box/qc.jsonl"))}; SY = ["chatterbox", "f5", "qwen"]
K = np.array([all(Q[r["uid"], c]["wer"] - Q[r["uid"], "genuine"]["wer"] <= .3 and .5 <= Q[r["uid"], c]["dur"] / Q[r["uid"], "genuine"]["dur"] <= 2 for c in SY) for r in T])
ir = {r["uid"]: r for r in csv.DictReader(open(R / "cache/ir.csv"))}; I = np.array([[float(ir[r["uid"]][k]) for k in ("drr", "t60", "c50")] for r in T])[K]; spk = np.array([r["speaker"] for r in T])[K]
P = json.load(open(R / "results/test.json"))["det"]; BB = ["w2vS", "w2vL", "mms300", "mms1b", "xlsr1b", "xlsr2b"]; DA = [b + "-da" for b in BB if (B / (b + "-da") / "test__qwen__measured.npy").exists()]
hit = lambda c, k: np.mean([np.load(B / d / f"test__{c}__{k}.npy")[K] > P[d]["threshold"] for d in DA], 0)      # share of augmented models that flag the clip
M = {c: hit(c, "measured") for c in ["genuine"] + SY}; C0 = {c: hit(c, "clean") for c in M}; u = np.unique(spk)
edge = [-99, 5, 10, 15, 99]; b = np.digitize(I[:, 0], edge[1:-1]); out = dict(models=DA, edges=edge, n=[int((b == j).sum()) for j in range(4)], caught={}, clean={})
def ci(x, m):
    s = [(x[m & (spk == v)].sum(), (m & (spk == v)).sum()) for v in u]; a = np.array(s, float); w = rng.multinomial(len(u), np.ones(len(u)) / len(u), 10000) @ a; return [float(x[m].mean()), *np.percentile(w[:, 0] / w[:, 1], [2.5, 97.5]).tolist()]
for c in M: out["caught"][c] = [ci(M[c], b == j) for j in range(4)]; out["clean"][c] = [ci(C0[c], b == j) for j in range(4)]
out["drr"] = np.percentile(I[:, 0], [5, 25, 50, 75, 95]).tolist(); out["t60"] = np.nanpercentile(I[:, 1], [5, 25, 50, 75, 95]).tolist()
V = [r for r in rows if r["split"] == "vctk"]; KV = np.array([all(Q[r["uid"], c]["wer"] - Q[r["uid"], "genuine"]["wer"] <= .3 and .5 <= Q[r["uid"], c]["dur"] / Q[r["uid"], "genuine"]["dur"] <= 2 for c in SY) for r in V])
ST = [("test", "genuine", "clean"), ("test", "genuine", "room"), ("test", "genuine", "vocos"), ("vctk", "genuine", "clean"), ("vctk", "genuine", "room"), ("test", "chatterbox", "clean"), ("test", "chatterbox", "room"), ("test", "f5", "clean"), ("test", "f5", "room"), ("test", "qwen", "clean"), ("test", "qwen", "room")]
out["strips"] = {d: dict(threshold=P[d]["threshold"], rows=[[*q, *np.percentile(np.load(B / d / f"{q[0]}__{q[1]}__{q[2]}.npy")[K if q[0] == "test" else KV], [5, 50, 95]).tolist()] for q in ST]) for d in ("w2vL-da", "xlsr1b-da")}
g = np.array([Q[r["uid"], "genuine"]["dur"] if k else np.nan for r, k in zip(V, KV)]); out["vctk_len"] = {d: [float((np.load(B / d / "vctk__genuine__clean.npy")[g >= 4.04] > P[d]["threshold"]).mean()), float((np.load(B / d / "vctk__genuine__clean.npy")[g < 4.04] > P[d]["threshold"]).mean())] for d in DA}
json.dump(out, open(R / "results/dose.json", "w"), indent=1); print(json.dumps(out)[:1800])
