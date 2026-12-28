"""Exploratory, written after the test scores were opened: is the evidence gone after a room, or do the public detectors not use it?
Linear probe on frozen XLS-R-300M features, trained on development speakers with (a) clean audio, (b) five chains without the room, (c) all six chains, each time with two
cloning systems, and tested on the third system and on other speakers. Cross-fitted: a probe is trained on half of the development speakers and its threshold (5% false alarms
on clean speech) comes from the other half; the two halves are averaged. Speaker bootstrap, 10,000 draws, development speakers resampled for the threshold.
usage: remedy.py [--full]   writes results/remedy[_full].json. --full keeps only sentences in which all four versions fill the 4.04 s window."""
import json, csv, pathlib, sys, numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import stats as S
R = pathlib.Path(__file__).resolve().parents[1]; SC = R / "cache/box/score"; B = SC / "xlsr300-frozen"; EV = ["clean", "pipeline", "mp3", "opus", "phone", "room"]; EX = ["reverb", "noise", "measured", "vocos", "encodec"]
SY = ["chatterbox", "f5", "qwen"]; DRAWS = 10000; FULL = "--full" in sys.argv
rows = [r for r in csv.DictReader(open(R / "manifest.csv")) if r["role"] == "target"]; rows.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"])); Q = {(q["uid"], q["cls"]): q for q in map(json.loads, open(R / "cache/box/qc.jsonl"))}


def keep(T):
    ok = np.array([all(Q[r["uid"], c]["wer"] - Q[r["uid"], "genuine"]["wer"] <= .3 and .5 <= Q[r["uid"], c]["dur"] / Q[r["uid"], "genuine"]["dur"] <= 2 for c in SY) for r in T])
    return ok & np.array([all(Q[r["uid"], c]["dur"] >= 4.04 for c in ["genuine"] + SY) for r in T]) if FULL else ok


T = {s: [r for r in rows if r["split"] == s] for s in ("dev", "test", "vctk")}; K = {s: keep(T[s]) for s in T}; SP = {s: np.array([r["speaker"] for r in T[s]])[K[s]] for s in T}; cache = {}
boot = {s: S.Boot(SP[s], DRAWS, 42) for s in ("test", "vctk")}; CELLS = [("test", k) for k in EV + EX] + [("vctk", k) for k in EV]


def F(s, c, k, d="xlsr300-frozen"):
    if (d, s, c, k) not in cache: cache[d, s, c, k] = np.load(SC / d / f"{s}__{c}__{k}.npy")[K[s]].astype(np.float32)
    return cache[d, s, c, k]


def threshold(x, spk, seed):
    """95th percentile of clean genuine development scores, for all speakers once and for every bootstrap draw."""
    b = S.Boot(spk, DRAWS, seed); ix = [np.flatnonzero(b.inv == k) for k in range(len(b.n))]           # same definition as in analysis.py
    return np.array([np.quantile(x[np.concatenate([np.repeat(ix[k], int(w[k])) for k in np.flatnonzero(w)])], .95) for w in b.w])


def flagged(x, th, b):
    """Share of clips above the threshold in every draw (speakers and threshold resampled together)."""
    out = np.empty(len(th)); W = b.w[:, b.inv]
    for i in range(0, len(th), 1000): j = slice(i, i + 1000); out[j] = ((x[None] > th[j, None]) * W[j]).sum(1) / W[j].sum(1)
    return out


est = lambda v: dict(est=float(v[0]), ci=S.ci(v[1:]).tolist()); summary = lambda q: {n: est(np.mean(v, 0)) for n, v in q.items()}
u = np.unique(SP["dev"]); half = np.isin(SP["dev"], u[::2]); out = {"n_dev": int(K["dev"].sum())}
for name, chains in (("clean", ["clean"]), ("no room", EV[:5]), ("six", EV)):
    allsys = {}; out[name] = {}
    for held in SY:
        one = {}; sy = ["genuine"] + [c for c in SY if c != held]
        for f, tr in enumerate((half, ~half)):
            X = np.concatenate([F("dev", c, k)[tr] for k in chains for c in sy]); Y = np.concatenate([np.full(tr.sum(), c != "genuine") for k in chains for c in sy])
            m = make_pipeline(StandardScaler(), LogisticRegression(C=.01, class_weight="balanced", max_iter=400)).fit(X, Y); th = threshold(m.decision_function(F("dev", "genuine", "clean")[~tr]), SP["dev"][~tr], 43 + f)
            for s, k in CELLS:
                a, b = m.decision_function(F(s, "genuine", k)), m.decision_function(F(s, held, k)); v = dict(auc=np.ravel(boot[s].auc(b[None], a)), fa=flagged(a, th, boot[s]), miss=1 - flagged(b, th, boot[s]))
                for n in v: one.setdefault(f"{s}:{k}", {}).setdefault(n, []).append(v[n]); allsys.setdefault(f"{s}:{k}", {}).setdefault(n, []).append(v[n])
        out[name][held] = {k: summary(q) for k, q in one.items()}
    out[name]["mean"] = {k: summary(q) for k, q in allsys.items()}
acc = {c: {} for c in SY + ["mean"]}
for d in [b + "-da" for b in ("w2vS", "w2vL", "mms300", "mms1b", "xlsr1b", "xlsr2b")]:                    # the six augmented public models on the same cells
    th = threshold(F("dev", "genuine", "clean", d), SP["dev"], 43)
    for s, k in CELLS:
        a = F(s, "genuine", k, d); fa = flagged(a, th, boot[s])
        for c in SY:
            b = F(s, c, k, d); v = dict(auc=np.ravel(boot[s].auc(b[None], a)), fa=fa, miss=1 - flagged(b, th, boot[s]))
            for t in (c, "mean"): [acc[t].setdefault(f"{s}:{k}", {}).setdefault(n, []).append(v[n]) for n in v]
out["public"] = {c: {k: summary(q) for k, q in A.items()} for c, A in acc.items()}
for k in ("public", "clean", "no room", "six"):
    for c in ["mean"] + SY: print(k.ljust(8), c.ljust(10), " ".join(f"{x.replace('test:', '').replace('vctk:', 'v:')} {v['auc']['est']:.2f}/{100 * v['fa']['est']:.0f}/{100 * v['miss']['est']:.0f}" for x, v in out[k][c].items()))
json.dump(out, open(R / f"results/remedy{'_full' if FULL else ''}.json", "w"), indent=1)
