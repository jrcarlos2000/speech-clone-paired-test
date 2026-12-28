"""EXPLORATORY analysis of the corrected loudspeaker chain (PROTOCOL-2-AMENDMENT.md). usage: colour_analysis.py [draws=10000]    writes results/x2_colour.json
LibriSpeech test sentences: clean and MIT room (first experiment), colour of a real loudspeaker and microphone, and both. Averages over the six augmented detectors, thresholds as in the main analysis."""
import sys, os, json, csv, pathlib, numpy as np; from scipy.stats import rankdata
R = pathlib.Path(__file__).resolve().parents[1]; [sys.path.insert(0, str(R / d)) for d in ("src", "x2", "box")]; import stats as S, ir as I
X2 = pathlib.Path(os.environ.get("X2", R / "cache/x2")); B1 = R / "cache/box"; DR = int(sys.argv[1]) if len(sys.argv) > 1 else 10000; SY = ["chatterbox", "f5", "qwen"]; CL = ["genuine"] + SY; BB = ("w2vS", "w2vL", "mms300", "mms1b", "xlsr1b", "xlsr2b"); DA = [b + "-da" for b in BB]; ND = [b + "-nda" for b in BB]
def man(s): r = [r for r in csv.DictReader(open(R / "manifest.csv")) if r["role"] == "target" and r["split"] == s]; r.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"])); return r
Q = {(q["uid"], q["cls"]): q for q in map(json.loads, open(B1 / "qc.jsonl"))}; ok = lambda u: all(Q[u, c]["wer"] - Q[u, "genuine"]["wer"] <= .3 and .5 <= Q[u, c]["dur"] / Q[u, "genuine"]["dur"] <= 2 for c in SY)
T = {s: man(s) for s in ("dev", "test")}; K = {s: np.array([ok(r["uid"]) for r in T[s]]) for s in T}; B = {s: S.Boot(np.array([r["speaker"] for r in T[s]])[K[s]], DR, 43 if s == "dev" else 42) for s in T}; P = B["test"]
est = lambda v: dict(est=float(v[0]), ci=S.ci(v[1:]).tolist())
def ld(d, c, k, s="test"): return np.load((X2 if k.startswith("colour") else B1) / "score" / d / f"{s}__{c}__{k}.npy").astype(float)[K[s]]
def share(x, th, b): return np.concatenate([((x[None] > th[i:i + 1000, None]) * b.w[i:i + 1000][:, b.inv]).sum(1) / b.w[i:i + 1000][:, b.inv].sum(1) for i in range(0, len(th), 1000)])
def level(x, b, fa=.05): o = np.argsort(x); c = np.cumsum(b.w[:, b.inv][:, o], 1); return x[o][np.argmax(c >= (1 - fa) * c[:, -1:] - 1e-9, 1)]
def fixed(x): b = B["dev"]; ix = [np.flatnonzero(b.inv == s) for s in range(len(b.n))]; return np.array([np.quantile(x[np.concatenate([np.repeat(ix[s], int(w[s])) for s in np.flatnonzero(w)])], .95) for w in b.w])
CH = dict(clean=["clean"], room=["measured"], colour=["colour0", "colour1", "colour2"], both=["colourroom"]); out = dict(draws=DR, groups={}, det={})
for g, L in (("da", DA), ("nda", ND), ("aasist", ["aasist"])):
    acc = {}
    for d in L:
        th = fixed(ld(d, "genuine", "clean", "dev")); out["det"][d] = {}
        for n, ks in CH.items():
            fa = np.mean([share(ld(d, "genuine", k), th, P) for k in ks], 0); ms = np.mean([[1 - share(ld(d, c, k), th, P) for k in ks] for c in SY], 1); mm = np.mean([[1 - share(ld(d, c, k), level(ld(d, "genuine", k), P), P) for k in ks] for c in SY], (0, 1))
            acc.setdefault(n, []).append(np.stack([fa, ms.mean(0), mm, *ms])); out["det"][d][n] = [float(q[0]) for q in acc[n][-1][:3]]
    out["groups"][g] = {n: {k: est(q) for k, q in zip(("fa", "miss", "miss_equal", "miss_chatterbox", "miss_f5", "miss_qwen"), np.mean(v, 0))} for n, v in acc.items()}
# setups: does colour alone explain how far genuine clips really move? (filters come from the same clips, so this is a share explained and no independent test)
Z = sorted(np.load(R / "cache/x2/train/colour_filters.npz").files); who = np.array([[I.assign(Z, i, j, 3) for j in range(3)] for i in np.flatnonzero(K["test"])]); rr = json.load(open(X2 / "replay/rows.json")); nm = {n: i for i, n in enumerate(json.load(open(X2 / "replay/orig_names.json"))["names"])}; seen = set(); keep = [i for i, r in enumerate(rr) if not (r["recorded_file"] in seen or seen.add(r["recorded_file"]))]
gi = np.array([i for i in keep if rr[i]["label"] != "spoof" and rr[i]["original_file"] in nm]); go = np.array([nm[rr[i]["original_file"]] for i in gi]); gu = np.array([rr[i]["uid"] for i in gi]); fi = np.array([i for i in keep if rr[i]["label"] == "spoof"]); fu = np.array([rr[i]["uid"] for i in fi])
cm = [n for n in Z if (gu == n).any() and (who == n).any()]; g = np.random.default_rng(42); pk = np.vstack([np.arange(len(cm)), g.integers(0, len(cm), (DR, len(cm)))])
def spear(a, c): x, y = rankdata(a, axis=1), rankdata(c, axis=1); x -= x.mean(1, keepdims=True); y -= y.mean(1, keepdims=True); return (x * y).sum(1) / np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))
C = {"genuine": [], "clones": []}; size = []
for d in DA:
    p, o = np.load(X2 / f"score/{d}/replay__all__played.npy").astype(float), np.load(X2 / f"score/{d}/replay__orig__clean.npy").astype(float); mv = lambda cs: np.mean([[ld(d, c, f"colour{j}") - ld(d, c, "clean") for j in range(3)] for c in cs], 0).T
    real, sim = np.array([(p[gi] - o[go])[gu == n].mean() for n in cm]), np.array([mv(["genuine"])[who == n].mean() for n in cm]); C["genuine"].append(spear(real[pk], sim[pk])); size.append([sim.mean() / real.mean()]); C["clones"].append(spear(np.array([p[fi][fu == n].mean() for n in cm])[pk], np.array([mv(SY)[who == n].mean() for n in cm])[pk]))
out["agreement"] = dict(n=len(cm), genuine_change=est(np.mean(C["genuine"], 0)), clones=est(np.mean(C["clones"], 0)), mean_shift_ratio=[float(q[0]) for q in size])
json.dump(out, open(os.environ.get("OUTC", R / "results/x2_colour.json"), "w"), indent=1); q = lambda e: f"{100 * e['est']:.0f} [{100 * e['ci'][0]:.0f},{100 * e['ci'][1]:.0f}]"
for g in out["groups"]: [print(g.ljust(6), n.ljust(7), {k: q(e) for k, e in v.items()}) for n, v in out["groups"][g].items()]
print(out["agreement"])
