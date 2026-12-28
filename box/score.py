"""usage: score.py <detector>[,<detector>...]   scores every win/*.npy; writes score/<det>/<name>.npy (and emb/ for the frozen probe)."""
import sys, os, time, numpy as np, torch
from common import *; import detectors as D
dev = os.environ.get("DEV", "cuda"); half = dev != "cpu"
for name in sys.argv[1].split(","):
    m = D.load(name).to(dev); t = time.time(); n = 0; B = int(os.environ.get("BATCH", 32 if "2b" in name else 64)); o = ROOT / os.environ.get("OUT", "score") / name; o.mkdir(parents=True, exist_ok=True)
    amp = half and name != "aasist"
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
        for f in sorted((ROOT / os.environ.get("WIN", "win")).glob("*.npy")):
            if (o / f.name).exists(): continue
            a = np.load(f, mmap_mode="r"); S = []; E = []
            for i in range(0, len(a), B):
                s, e = m(torch.from_numpy(np.array(a[i:i + B])).to(dev).float() / 32767); S.append(s.float().cpu().numpy())
                if name == "xlsr300-frozen": E.append(e.float().cpu().numpy())
            if E: np.save(o / f.name, np.concatenate(E).astype(np.float32))
            else: np.save(o / f.name, np.concatenate(S))
            n += len(a)
    print("SCORED", name, n, "clips", round(time.time() - t), "s", flush=True); del m; torch.cuda.empty_cache() if half else None
