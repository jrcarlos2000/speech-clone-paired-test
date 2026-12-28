"""Score rendered audio. usage: score.py <detector> <device> <list.txt> <out.npz>
list.txt: one wav path per line. Writes scores and mean-pooled embeddings; resumable by output file."""
import sys, os, numpy as np, torch, soundfile as sf, time
import detectors as D
name, dev, lst, out = sys.argv[1:5]; paths = open(lst).read().split("\n"); paths = [p for p in paths if p]
if dev == "cpu": torch.set_num_threads(int(os.environ.get("NT", "4")))
m = D.load(name).to(dev); S = []; E = []; t = time.time(); B = 16
with torch.inference_mode():
    for i in range(0, len(paths), B):
        x = torch.from_numpy(np.stack([D.window(sf.read(p, dtype="float32")[0]) for p in paths[i:i + B]])).to(dev)
        s, e = m(x); S.append(s.float().cpu().numpy()); E.append(e.float().cpu().numpy().astype(np.float16))
np.savez(out, paths=np.array(paths), score=np.concatenate(S), emb=np.concatenate(E))
print(name, dev, len(paths), "clips", round(time.time() - t, 1), "s", flush=True)
