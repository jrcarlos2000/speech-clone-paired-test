"""Exploratory: the table of score shifts, on VCTK. Same definition as shift.py, with V taken on VCTK and, for comparison, in LibriSpeech units. Writes results/shift_vctk.json."""
import json, csv, pathlib, numpy as np, stats as S
R = pathlib.Path(__file__).resolve().parents[1]; SC = R / "cache/box"; SY = ["chatterbox", "f5", "qwen"]; CL = ["genuine"] + SY; D = json.load(open(R / "results/test.json"))["det"]; DA = [d for d in D if d.endswith("-da")]; EV = ["clean", "pipeline", "mp3", "opus", "phone", "room"]
rows = [r for r in csv.DictReader(open(R / "manifest.csv")) if r["role"] == "target" and r["split"] == "vctk"]; rows.sort(key=lambda r: (int(r["speaker"]), r["uid"])); Q = {(q["uid"], q["cls"]): q for q in map(json.loads, open(SC / "qc.jsonl"))}
K = np.array([all(Q[r["uid"], c]["wer"] - Q[r["uid"], "genuine"]["wer"] <= .3 and .5 <= Q[r["uid"], c]["dur"] / Q[r["uid"], "genuine"]["dur"] <= 2 for c in SY) for r in rows]); b = S.Boot(np.array([r["speaker"] for r in rows])[K], 10000, 42); A = {"vctk": [], "libri": []}; st = []
for d in DA:
    m = b.mean(np.stack([[np.load(SC / f"score/{d}/vctk__{c}__{k}.npy")[K].astype(np.float64) for k in EV] for c in CL])); V = (m[:, 1:] - m[:, :1]).mean((1, 2)); x = m - m[:, :, :1]
    A["vctk"].append(x / V[:, None, None]); A["libri"].append(x / D[d]["V"]["est"]); st.append((m[:, :, 0] - m[:, :1, 0]) / V[:, None])
E = lambda a: dict(est=float(a[0]), ci=S.ci(a[1:]).tolist()); out = dict(n=int(K.sum()))
for u, L in A.items(): a = np.mean(L, 0); out[u] = {c: {k: E(a[:, j, i]) for i, k in enumerate(EV)} for j, c in enumerate(CL)}
e = np.mean(st, 0); out["start"] = {c: E(e[:, j]) for j, c in enumerate(CL)}; json.dump(out, open(R / "results/shift_vctk.json", "w"), indent=1)
for u in A: print(u); [print("  ", c.ljust(11), " ".join(f"{k} {v['est']:+.2f}[{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}]" for k, v in out[u][c].items() if k != "clean")) for c in CL]
print(out["n"], {c: round(v["est"], 2) for c, v in out["start"].items()})
