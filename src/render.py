"""Render every (clip, chain) pair to cache/rendered/<split>.npz-style folders of int16 16 kHz wavs. Parallel, resumable.
usage: render.py <split> [workers]   clip classes: genuine, chatterbox, f5"""
import csv, sys, pathlib, soundfile as sf, numpy as np
from concurrent.futures import ProcessPoolExecutor
import chains as C
R = pathlib.Path(__file__).resolve().parents[1]
def src(r, cls): return R / r["path"] if cls == "genuine" else R / "cache/clones" / cls / f"{r['uid']}.wav"
def job(a):
    r, cls = a; p = src(r, cls)
    if not p.exists(): return f"missing {cls} {r['uid']}"
    out = {c: R / "cache/rendered" / c / cls / f"{r['uid']}.wav" for c in C.CHAINS}
    if all(o.exists() for o in out.values()): return None
    x, sr = sf.read(str(p), dtype="float32"); x = C.level(x, sr)
    for c, o in out.items():
        o.parent.mkdir(parents=True, exist_ok=True)
        y = x if c == "clean" else C.finish(C.CHAINS[c](x, f"{r['uid']}"))
        sf.write(str(o), y, C.SR, subtype="PCM_16")
if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(R / "manifest.csv")) if r["role"] == "target" and r["split"] == sys.argv[1]]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 5) as ex:
        msg = [m for m in ex.map(job, [(r, c) for r in rows for c in ("genuine", "chatterbox", "f5")], chunksize=4) if m]
    print(len(msg), "missing;", msg[:3])
