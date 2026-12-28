"""EXPLORATORY: why is clean genuine EARS speech flagged? Scores of the controls written by controls.py. usage: controls_analysis.py [draws=10000]    writes results/x2_controls.json
Share of genuine clips flagged at the threshold of the first experiment (5% on clean LibriSpeech development speech) and at each model's own zero, averaged over the augmented detectors. Intervals: speakers and development speakers resampled."""
import sys, os, json, csv, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); import stats as S
X2 = pathlib.Path(os.environ.get("X2", R / "cache/x2")); B1 = R / "cache/box"; DR = int(sys.argv[1]) if len(sys.argv) > 1 else 10000; SY = ["chatterbox", "f5", "qwen"]; BB = ("w2vS", "w2vL", "mms300", "mms1b", "xlsr1b", "xlsr2b")
def man(p, s): r = [r for r in csv.DictReader(open(p)) if r["role"] == "target" and r["split"] == s]; r.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"])); return r
def kept(t, p): Q = {(q["uid"], q["cls"]): q for q in map(json.loads, open(p))}; return np.array([all(Q[r["uid"], c]["wer"] - Q[r["uid"], "genuine"]["wer"] <= .3 and .5 <= Q[r["uid"], c]["dur"] / Q[r["uid"], "genuine"]["dur"] <= 2 for c in SY) for r in t])
T = dict(dev=man(R / "manifest.csv", "dev"), test=man(R / "manifest.csv", "test"), ears=man(R / "manifest2.csv", "ears")); K = {s: kept(T[s], (X2 if s == "ears" else B1) / "qc.jsonl") for s in T}; B = {s: S.Boot(np.array([r["speaker"] for r in T[s]])[K[s]], DR, dict(dev=43, test=42, ears=44)[s]) for s in T}
est = lambda v: dict(est=float(v[0]), ci=S.ci(v[1:]).tolist()); w = {s: b.w[:, b.inv] for s, b in B.items()}
def share(x, th, s): return np.concatenate([((x[None] > th[i:i + 1000, None]) * w[s][i:i + 1000]).sum(1) / w[s][i:i + 1000].sum(1) for i in range(0, len(th), 1000)])
def fixed(x): b = B["dev"]; ix = [np.flatnonzero(b.inv == s) for s in range(len(b.n))]; return np.array([np.quantile(x[np.concatenate([np.repeat(ix[s], int(q[s])) for s in np.flatnonzero(q)])], .95) for q in b.w])
F = dict(test_clean=("test", B1, "test__genuine__clean"), test_hp=("test", X2, "ctl__test__hp"), ears_clean=("ears", X2, "ears__genuine__clean"), ears_raw=("ears", X2, "ctl__ears__raw"), ears_noise40=("ears", X2, "ctl__ears__noise40"), ears_noise30=("ears", X2, "ctl__ears__noise30"), ears_mp3=("ears", X2, "ears__genuine__mp3"), ears_room=("ears", X2, "ears__genuine__room")); out = dict(draws=DR, n=int(K["ears"].sum()))
for g, L in (("da", [b + "-da" for b in BB]), ("nda", [b + "-nda" for b in BB]), ("aasist", ["aasist"])):
    L = [d for d in L if all((r / "score" / d / f"{n}.npy").exists() for _, r, n in F.values())]; out[g] = dict(models=L)
    if not L: continue
    ld = lambda d, k: np.load(F[k][1] / "score" / d / f"{F[k][2]}.npy").astype(float)[K[F[k][0]]]; th = {d: fixed(np.load(B1 / "score" / d / "dev__genuine__clean.npy").astype(float)[K["dev"]]) for d in L}
    for k, (s, _, _) in F.items(): V = [share(ld(d, k), th[d], s) for d in L]; out[g][k] = dict(fa=est(np.mean(V, 0)), zero=est(np.mean([share(ld(d, k), 0 * th[d], s) for d in L], 0)), by_model=[float(v[0]) for v in V])
json.dump(out, open(os.environ.get("OUTK", R / "results/x2_controls.json"), "w"), indent=1)
for g in ("da", "nda", "aasist"): print(g, out[g]["models"]); [print("  ", k.ljust(13), "FA %.0f [%.0f,%.0f]  own zero %.0f  by model" % (100 * v["fa"]["est"], *[100 * c for c in v["fa"]["ci"]], 100 * v["zero"]["est"]), [round(100 * x) for x in v["by_model"]]) for k, v in out[g].items() if k != "models"]
