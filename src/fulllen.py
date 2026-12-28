"""Exploratory: does the room also hide clones when detectors hear the whole clip? Threshold from whole clean development clips; every second test sentence. Writes results/fulllen.json."""
import json, csv, pathlib, numpy as np, stats as S
R = pathlib.Path(__file__).resolve().parents[1]; F = R / "cache/box/score_fulllen"; W = R / "cache/box/score"; SY = ["chatterbox", "f5", "qwen"]; CL = ["genuine"] + SY; out = {}
rows = [r for r in csv.DictReader(open(R / "manifest.csv")) if r["role"] == "target"]; rows.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"])); Q = {(q["uid"], q["cls"]): q for q in map(json.loads, open(R / "cache/box/qc.jsonl"))}
ok = lambda T: np.array([all(Q[r["uid"], c]["wer"] - Q[r["uid"], "genuine"]["wer"] <= .3 and .5 <= Q[r["uid"], c]["dur"] / Q[r["uid"], "genuine"]["dur"] <= 2 for c in SY) for r in T])
V, T = [[r for r in rows if r["split"] == s] for s in ("dev", "test")]; KV, KT = ok(V), ok(T); H = np.arange(len(T)) % 2 == 0; m = KT[::2]; b = S.Boot(np.array([r["speaker"] for r in T])[::2][m], 10000, 42); acc = {}
MD = sorted(p.name for p in F.iterdir() if (p / "test__qwen__room.npy").exists())
for d in MD:
    for tag in ("whole", "window"):
        g = (lambda s, c, k: np.load(F / d / f"{s}__{c}__{k}.npy")[KV if s == "dev" else m]) if tag == "whole" else (lambda s, c, k: np.load(W / d / f"{s}__{c}__{k}.npy")[KV if s == "dev" else KT & H]); th = np.quantile(g("dev", "genuine", "clean"), .95)
        for k in ("clean", "room"):
            x = {c: b.mean((g("test", c, k) > th).astype(float)) for c in CL}; A = np.mean([np.ravel(b.auc(g("test", c, k)[None], g("test", "genuine", k))) for c in SY], 0)
            for n, v in (("fa", x["genuine"]), ("miss", 1 - np.mean([x[c] for c in SY], 0)), ("auc", A), ("miss_chatterbox", 1 - x["chatterbox"])): acc.setdefault(f"{tag}.{k}.{n}", []).append(v)
out = dict(models=MD, sentences=int(m.sum()), **{k: dict(est=float(np.mean(v, 0)[0]), ci=S.ci(np.mean(v, 0)[1:]).tolist(), by_model=[float(x[0]) for x in v]) for k, v in acc.items()})
json.dump(out, open(R / "results/fulllen.json", "w"), indent=1); print(MD, out["sentences"]); [print(k, round(v["est"], 3), np.round(v["ci"], 3), np.round(v["by_model"], 2)) for k, v in out.items() if isinstance(v, dict)]
