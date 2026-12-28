"""Implementation check: 500 genuine + 500 fake clips of In-the-Wild (Mueller et al. 2022), read by HTTP range from the authors' zip.
Published error rates exist for all these detectors, so a wrong re-implementation would show. Writes win_itw/{raw,level}__{genuine,fake}.npy"""
import io, csv, zipfile, struct, zlib, urllib.request, numpy as np, soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from common import *; import chains as C
from detectors import window
URL = "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip"
def get(a, b):
    for t in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"}), timeout=60).read()
        except Exception as e:
            if t == 4: raise
            time.sleep(2 * t + 1)
class Tail(io.RawIOBase):
    """Seekable view of the remote file, with its last 8 MB cached (the central directory lives there)."""
    def __init__(s): s.n = int(urllib.request.urlopen(urllib.request.Request(URL, method="HEAD")).headers["Content-Length"]); s.o = s.n - (8 << 20); s.b = get(s.o, s.n - 1); s.p = 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, k, w=0): s.p = k if w == 0 else s.p + k if w == 1 else s.n + k; return s.p
    def read(s, k=-1):
        k = s.n - s.p if k < 0 else min(k, s.n - s.p); r = s.b[s.p - s.o: s.p - s.o + k] if s.p >= s.o else get(s.p, s.p + k - 1); s.p += len(r); return r
def member(i):
    h = get(i.header_offset, i.header_offset + 30 + len(i.filename) + 400 + i.compress_size); n, e = struct.unpack("<HH", h[26:30]); d = h[30 + n + e: 30 + n + e + i.compress_size]
    return d if i.compress_type == 0 else zlib.decompress(d, -15)
Z = zipfile.ZipFile(Tail()); I = {i.filename.split("/")[-1]: i for i in Z.infolist() if "__MACOSX" not in i.filename}
meta = list(csv.DictReader(io.StringIO(member(I["meta.csv"]).decode()))); print(len(meta), meta[0], flush=True); g = np.random.default_rng(42); (ROOT / "win_itw").mkdir(exist_ok=True)
for lab, name in (("bona-fide", "genuine"), ("spoof", "fake")):
    F = sorted(r["file"] for r in meta if r["label"] == lab); F = [F[k] for k in g.permutation(len(F))[:500]]
    def f(n): x, sr = sf.read(io.BytesIO(member(I[n])), dtype="float32"); x = x if x.ndim == 1 else x.mean(1); return (np.clip(window(x if sr == 16000 else C.librosa.resample(x, orig_sr=sr, target_sr=16000)), -1, 1) * 32767).astype(np.int16), (np.clip(window(C.level(x, sr)), -1, 1) * 32767).astype(np.int16)
    with ThreadPoolExecutor(8) as ex: O = list(ex.map(f, F))
    for j, st in enumerate(("raw", "level")): np.save(ROOT / "win_itw" / f"{st}__{name}.npy", np.stack([o[j] for o in O]))
    print("ITW", name, len(O), flush=True)
print("ITW_DONE", flush=True)
