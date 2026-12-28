"""(clip, chain) -> 4.04 s window. Output: win/<split>__<cls>__<chain>.npy int16 [n, 64600] in TG order, and feat/*.npy.
usage: render.py <cls> <workers> [split,...]    default: dev,test,vctk. Waits for each clip to exist, so it can run while generation is still going."""
import sys, time, os, numpy as np, soundfile as sf
os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from common import *; import chains as C, feats as FT
from detectors import window
cls = sys.argv[1]; SP = {s: [r for r in TG if r["split"] == s] for s in (sys.argv[3].split(",") if len(sys.argv) > 3 else ("dev", "test", "vctk"))}; CH = list(C.CHAINS)
def path(u): return ROOT / "genuine" / f"{u}.flac" if cls == "genuine" else ROOT / "clones" / cls / f"{u}.wav"
def job(a):
    s, i, u = a; p = path(u); t = time.time()
    while not p.exists():
        if time.time() - t > 5400: raise RuntimeError(f"never appeared {p}")
        time.sleep(3)
    x, sr = sf.read(str(p), dtype="float32"); x = C.level(x, sr); sf.write(str(ROOT / "level" / f"{cls}__{u}.wav"), x, C.SR, subtype="PCM_16")
    for c in CH:
        y = window(x if c == "clean" else C.finish(C.CHAINS[c](x, u)))
        np.load(ROOT / "win" / f"{s}__{cls}__{c}.npy", mmap_mode="r+")[i] = (np.clip(y, -1, 1) * 32767).astype(np.int16)
        np.load(ROOT / "feat" / f"{s}__{cls}__{c}.npy", mmap_mode="r+")[i] = FT.feats(y)
if __name__ == "__main__":
    for d in ("win", "feat", "level"): (ROOT / d).mkdir(exist_ok=True)
    for s in SP:
        for c in CH:
            np.lib.format.open_memmap(ROOT / "win" / f"{s}__{cls}__{c}.npy", "w+", np.int16, (len(SP[s]), 64600)); np.lib.format.open_memmap(ROOT / "feat" / f"{s}__{cls}__{c}.npy", "w+", np.float32, (len(SP[s]), 50))
    J = [(s, i, r["uid"]) for s in SP for i, r in enumerate(SP[s])]; t = time.time()
    with ProcessPoolExecutor(int(sys.argv[2])) as ex: list(ex.map(job, J))
    open(ROOT / "done" / ("render_" + "_".join([cls] + sys.argv[3:])), "w").write("ok"); print("RENDER_DONE", cls, round(time.time() - t), "s", flush=True)
