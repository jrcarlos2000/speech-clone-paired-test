"""Random scores with known effects, to test analysis.py before any real score exists. usage: fake.py <dir> <replay rows.json|meta.json>"""
import sys, json, csv, pathlib, numpy as np
O = pathlib.Path(sys.argv[1]); R = pathlib.Path(__file__).resolve().parents[1]; g = np.random.default_rng(0); (O / "root").mkdir(parents=True, exist_ok=True); (O / "replay").mkdir(exist_ok=True)
rows = [dict(split="ears", subset="unscripted" if k < 5 else "read", speaker=str(9000 + s), role="target", uid=f"{9000 + s}-{k:02d}") for s in range(1, 108) for k in range(1, 7)]
w = csv.DictWriter(open(O / "root/manifest.csv", "w"), rows[0].keys()); w.writeheader(); w.writerows(rows); CL = ["genuine", "chatterbox", "f5", "qwen"]
open(O / "qc.jsonl", "w").write("\n".join(json.dumps(dict(uid=r["uid"], cls=c, wer=.05, dur=8., sim=.9, sim_other=.6)) for r in rows for c in CL)); M = [r for r in json.load(open(sys.argv[2])) if r["language"] == "en"]; M.sort(key=lambda r: r["recorded_file"])
json.dump([dict(r, dur=8.) for r in M], open(O / "replay/rows.json", "w")); nm = sorted({r["original_file"] for r in M if r["label"] != "spoof"}); [r.setdefault("dur", 8.) for r in M]; json.dump(dict(names=nm, dur=[8.] * len(nm)), open(O / "replay/orig_names.json", "w")); f = np.array([r["label"] == "spoof" for r in M]); U = sorted({r["uid"] for r in M}); u = np.array([U.index(r["uid"]) for r in M]); hard = g.normal(size=len(U))
from collections import Counter; sys.path[:0] = [str(R / "x2"), str(R / "box")]; import ir as I; IRS = I.load(O / "root/ir"); H = np.array([[hard[U.index(I.assign(IRS, i, j, 3))] for j in range(3)] for i in range(438)])
for d in ["aasist", "xlsr300-frozen"] + [b + s for b in ("w2vS", "w2vL", "mms300", "mms1b", "xlsr1b", "xlsr2b") for s in ("-da", "-nda")]:
    p = O / "score" / d; p.mkdir(parents=True, exist_ok=True); D = np.load(R / f"cache/box/score/{d}/dev__genuine__clean.npy"); z = d == "xlsr300-frozen"; mu, sd = D.mean(0), D.std(0) + 1e-6; mk = lambda n, shift: (mu + sd * (g.normal(size=(n, D.shape[1])) if z else g.normal(size=n)) + sd * (shift[:, None] if z and np.ndim(shift) else shift)).astype(np.float32)
    np.save(p / "check__genuine__clean.npy", D)
    sp = np.repeat(g.normal(size=107) * .3, 6)
    for ic, c in enumerate(CL):
        for k, gone in dict(clean=0, pipeline=.1, mp3=.2, opus=0, phone=.3, room=.7, measured=.6, speaker=.6).items(): np.save(p / f"ears__{c}__{k}.npy", mk(642, sp + (0 if ic == 0 else 3 * (1 - gone))))
        for j in range(3): np.save(p / f"test__{c}__speaker{j}.npy", mk(438, (0 if ic == 0 else 1.2) + .5 * H[:, j]))
    np.save(p / "replay__orig__clean.npy", mk(len(nm), 0.)); np.save(p / "replay__all__played.npy", mk(len(M), f * 1.2 + .5 * hard[u]))
(O / "score_rooms").mkdir(exist_ok=True); n = lambda k, shift=0.: (g.normal(size=k) + shift).astype(np.float32); gain = dict(noroom=1.2, six=1.8, mit=2.2, clean=.8)     # networks trained with rooms separate played clips better
for a, e in gain.items():
    for q in range(5): np.savez(O / f"score_rooms/{a}__all__s{q}.npz", loss=np.zeros(3), replay__all__played=n(len(M), f * e + .3 * hard[u]), replay__orig__clean=n(len(nm)), **{f"test__{c}__{k}": n(438, 0 if c == "genuine" else 3) for c in CL for k in ("clean", "room", "measured")}, **{f"ears__genuine__{k}": n(642) for k in ("clean", "room", "measured", "speaker")})
    for q in range(2):
        for h in CL[1:]:
            if not (h == "qwen" and q == 1): np.savez(O / f"score_rooms/{a}__{h}__s{q}.npz", **{f"test__{c}__{k}": n(438, 0 if c == "genuine" else e) for c in ("genuine", h) for k in ("clean", "room", "measured", "speaker0", "speaker1", "speaker2")}, **{f"ears__{c}__{k}": n(642, 0 if c == "genuine" else e) for c in ("genuine", h) for k in ("clean", "room", "measured", "speaker")})
