"""Exploratory: how far each chain moves the mean score of genuine speech and of each cloning system, relative to clean audio, in units of the voice effect V,
averaged over the six augmented models. Speaker bootstrap, 10,000 draws. Also the share of In-the-Wild genuine clips flagged at the LibriSpeech threshold, and the check
of the re-implementation on full-length In-the-Wild clips. Writes results/shift.json."""
import json, csv, pathlib, numpy as np, stats as S
R = pathlib.Path(__file__).resolve().parents[1]; SC = R / "cache/box"; SY = ["chatterbox", "f5", "qwen"]; CL = ["genuine"] + SY; D = json.load(open(R / "results/test.json"))["det"]; DA = [d for d in D if d.endswith("-da")]
EV = ["clean", "pipeline", "mp3", "opus", "phone", "room"]; EX = ["reverb", "noise", "measured", "encodec", "vocos", "perth"]
rows = [r for r in csv.DictReader(open(R / "manifest.csv")) if r["role"] == "target" and r["split"] == "test"]; rows.sort(key=lambda r: (int(r["speaker"]), r["uid"])); Q = {(q["uid"], q["cls"]): q for q in map(json.loads, open(SC / "qc.jsonl"))}
K = np.array([all(Q[r["uid"], c]["wer"] - Q[r["uid"], "genuine"]["wer"] <= .3 and .5 <= Q[r["uid"], c]["dur"] / Q[r["uid"], "genuine"]["dur"] <= 2 for c in SY) for r in rows]); b = S.Boot(np.array([r["speaker"] for r in rows])[K], 10000, 42)
L = lambda d, c, k: np.load(SC / f"score/{d}/test__{c}__{k}.npy")[K].astype(np.float64); st = np.zeros((len(DA), b.w.shape[0], 4)); acc = np.zeros((len(DA), b.w.shape[0], 4, len(EV + EX)))
for i, d in enumerate(DA):
    m = b.mean(np.stack([[L(d, c, k) for k in EV + EX] for c in CL])); V = (m[:, 1:, :6] - m[:, :1, :6]).mean((1, 2)); acc[i] = (m - m[:, :, :1]) / V[:, None, None]; st[i] = (m[:, :, 0] - m[:, :1, 0]) / V[:, None]
a = acc.mean(0); out = dict(models=DA, chains=EV + EX, shift={c: {k: dict(est=float(a[0, j, i]), ci=S.ci(a[1:, j, i]).tolist()) for i, k in enumerate(EV + EX)} for j, c in enumerate(CL)})
e = st.mean(0); out["start"] = {c: dict(est=float(e[0, j]), ci=S.ci(e[1:, j]).tolist()) for j, c in enumerate(CL)}   # distance from genuine speech on clean audio
VK = json.load(open(R / "results/vctk.json"))["det"]; out["corpus"] = float(np.mean([(VK[d]["genuine_mean"][0] - D[d]["genuine_mean"][0]) / D[d]["V"]["est"] for d in DA]))   # VCTK against LibriSpeech genuine, clean, same unit
W = lambda d, f: np.load(SC / f"score_itw/{d}/{f}.npy"); out["itw_flagged"] = {d: float((W(d, "level__genuine") > D[d]["threshold"]).mean()) for d in D}
P = json.load(open(R / "results/itw.json")); FU = SC / "score_itw_full"
if FU.exists(): out["itw_full"] = {d: 100 * S.eer(np.load(FU / f"{d}__fake.npy"), np.load(FU / f"{d}__genuine.npy")) for d in DA if (FU / f"{d}__fake.npy").exists()}; ln = np.concatenate([np.load(FU / f"len__{c}.npy") for c in ("genuine", "fake")]); out["itw_len"] = [float(np.median(ln)), float((ln < 4.04).mean())]
json.dump(out, open(R / "results/shift.json", "w"), indent=1)
for c in CL: print(c.ljust(11), " ".join(f"{k} {v['est']:+.2f}[{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}]" for k, v in out["shift"][c].items() if k != "clean"))
print(out["corpus"], out["start"]); print(out["itw_flagged"], out.get("itw_full"), out.get("itw_len"))
