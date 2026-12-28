"""Exploratory, added after an outside read of the draft: remedy.py compares probes at one threshold, where their false alarms in a room differ (1% against 20%).
Here every detector gets its own threshold on each chain, so that all have the same false alarms there, and we compare missed clones. That threshold is set on the test genuine clips
of the same chain, so these are descriptions of separation, not of deployed error. Speaker bootstrap, 10,000 draws. Writes results/matched_fa.json."""
import json, csv, pathlib, numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import stats as S
R = pathlib.Path(__file__).resolve().parents[1]; SC = R / "cache/box/score"; EV = ["clean", "pipeline", "mp3", "opus", "phone", "room"]; SY = ["chatterbox", "f5", "qwen"]; FA = (.05, .1, .2); CH = ("clean", "room", "measured")
rows = [r for r in csv.DictReader(open(R / "manifest.csv")) if r["role"] == "target"]; rows.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"])); Q = {(q["uid"], q["cls"]): q for q in map(json.loads, open(R / "cache/box/qc.jsonl"))}
T = {s: [r for r in rows if r["split"] == s] for s in ("dev", "test")}; ok = lambda r: all(Q[r["uid"], c]["wer"] - Q[r["uid"], "genuine"]["wer"] <= .3 and .5 <= Q[r["uid"], c]["dur"] / Q[r["uid"], "genuine"]["dur"] <= 2 for c in SY)
K = {s: np.array([ok(r) for r in T[s]]) for s in T}; SP = {s: np.array([r["speaker"] for r in T[s]])[K[s]] for s in T}; F = lambda s, c, k, d="xlsr300-frozen": np.load(SC / d / f"{s}__{c}__{k}.npy")[K[s]].astype(np.float32)
b = S.Boot(SP["test"], 10000, 42); W = b.w[:, b.inv]; tot = W.sum(1)


def miss(g, x, fa):
    """Missed clones at the lowest threshold that keeps false alarms on g at or under fa, in every draw."""
    o = np.argsort(g); c = np.cumsum(W[:, o], 1) / tot[:, None]; th = g[o][np.argmax(c >= 1 - fa - 1e-9, 1)]
    return np.concatenate([((x[None] <= th[i:i + 1000, None]) * W[i:i + 1000]).sum(1) / tot[i:i + 1000] for i in range(0, len(th), 1000)])


acc = {}; add = lambda n, k, g, x: [acc.setdefault((n, k, fa), []).append(miss(g, x, fa)) for fa in FA]
u = np.unique(SP["dev"]); half = np.isin(SP["dev"], u[::2])
for n, chains in (("clean", ["clean"]), ("no room", EV[:5]), ("six", EV)):
    for held in SY:
        sy = ["genuine"] + [c for c in SY if c != held]
        for tr in (half, ~half):
            X = np.concatenate([F("dev", c, k)[tr] for k in chains for c in sy]); Y = np.concatenate([np.full(tr.sum(), c != "genuine") for k in chains for c in sy])
            m = make_pipeline(StandardScaler(), LogisticRegression(C=.01, class_weight="balanced", max_iter=400)).fit(X, Y)
            for k in CH: add(n, k, m.decision_function(F("test", "genuine", k)), m.decision_function(F("test", held, k)))
for d in ("w2vS", "w2vL", "mms300", "mms1b", "xlsr1b", "xlsr2b"):
    for k in CH:
        for c in SY: add("public", k, F("test", "genuine", k, d + "-da"), F("test", c, k, d + "-da"))
M = {k: np.mean(v, 0) for k, v in acc.items()}; est = lambda v: dict(est=float(v[0]), ci=S.ci(v[1:]).tolist())
out = {n: {k: {str(fa): est(M[n, k, fa]) for fa in FA} for k in CH} for n in ("public", "clean", "no room", "six")}; out["clean minus six"] = {k: {str(fa): est(M["clean", k, fa] - M["six", k, fa]) for fa in FA} for k in CH}
json.dump(out, open(R / "results/matched_fa.json", "w"), indent=1)
for n, v in out.items(): print(n.ljust(16), " | ".join(f"{k} " + " ".join(f"{100 * e['est']:.0f} [{100 * e['ci'][0]:.0f},{100 * e['ci'][1]:.0f}]" for e in q.values()) for k, q in v.items()))
