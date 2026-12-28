"""Exploratory: clean against room with whole clips instead of the 4.04 s window. All clean genuine development clips (for the threshold) and every second test sentence,
all four versions. One clip at a time, no padding. Writes score_fulllen/<det>/<split>__<cls>__<chain>.npy (rows: development order; test order, every second sentence)."""
import sys, numpy as np, soundfile as sf, torch
from concurrent.futures import ProcessPoolExecutor
from common import *; import chains as C, detectors as D
J = [("dev", "genuine", "clean")] + [("test", c, k) for c in ("genuine", "chatterbox", "f5", "qwen") for k in ("clean", "room")]
U = {"dev": [r["uid"] for r in TG if r["split"] == "dev"], "test": [r["uid"] for r in TG if r["split"] == "test"][::2]}
def job(a): c, k, u = a; x, _ = sf.read(str(ROOT / "level" / f"{c}__{u}.wav"), dtype="float32"); return x if k == "clean" else C.finish(C.CHAINS[k](x, u)).astype(np.float32)
if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: X = {j: list(ex.map(job, [(j[1], j[2], u) for u in U[j[0]]], chunksize=16)) for j in J}
    print("RENDERED", {k[1] + k[2]: round(float(np.median([len(x) for x in v])) / 16000, 1) for k, v in X.items()}, flush=True)
    for d in sys.argv[1].split(","):
        o = ROOT / "score_fulllen" / d; o.mkdir(parents=True, exist_ok=True); t = time.time(); m = D.load(d).cuda()
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            for j, L in X.items(): np.save(o / ("__".join(j) + ".npy"), np.concatenate([m(torch.from_numpy(x)[None].cuda())[0].float().cpu().numpy() for x in L]))
        print("FULLROOM", d, round(time.time() - t), "s", flush=True); del m; torch.cuda.empty_cache()
