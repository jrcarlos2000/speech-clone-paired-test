"""Implementation check on 1,000 In-the-Wild clips against the published equal error rates (AntiDeepfake Table II)."""
import json, pathlib, numpy as np, stats as S
R = pathlib.Path(__file__).resolve().parents[1]; P = {"w2vS-da": 4.23, "w2vS-nda": 4.65, "w2vL-da": 1.91, "w2vL-nda": 2.25, "mms300-da": 2.90, "mms300-nda": 2.00, "mms1b-da": 1.82, "mms1b-nda": 1.87, "xlsr1b-da": 1.35, "xlsr1b-nda": 1.36, "xlsr2b-da": 1.23, "xlsr2b-nda": 1.31, "aasist": 43.01}
out = {}
for d, pub in P.items():
    f = R / "cache/box/score_itw" / d
    if not all((f / f"{s}__{c}.npy").exists() for s in ("raw", "level") for c in ("genuine", "fake")): continue
    out[d] = dict(published=pub, **{st: 100 * S.eer(np.load(f / f"{st}__fake.npy"), np.load(f / f"{st}__genuine.npy")) for st in ("raw", "level")}, zero=[float((np.load(f / f"level__{c}.npy") > 0).mean()) for c in ("genuine", "fake")])
    print(f"{d:11s} published {pub:5.2f}  ours raw {out[d]['raw']:5.2f}  levelled {out[d]['level']:5.2f}   share above 0: genuine {out[d]['zero'][0]:.2f} fake {out[d]['zero'][1]:.2f}")
json.dump(out, open(R / "results/itw.json", "w"), indent=1)
