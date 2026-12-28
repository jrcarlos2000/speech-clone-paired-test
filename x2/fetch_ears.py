"""Downloads only the parts of EARS we use, by byte range from the per-speaker zip files, and keeps them as 24 kHz mono FLAC.
Per speaker: freeform_speech_01 (first 75 s, source of the reference), freeform_speech_02 (first 125 s, source of the unscripted targets) and two 'regular' read passages of 6-12.5 s raw length.
usage: python -I fetch_ears.py <out dir>"""
import io, sys, zipfile, urllib.request, random, pathlib, time, concurrent.futures as cf
import numpy as np, soundfile as sf, soxr
O = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None; BASE = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset/"
class Remote(io.RawIOBase):
    def __init__(s, u):
        for a in range(6):
            try: r = urllib.request.urlopen(urllib.request.Request(u, method="HEAD"), timeout=60); break
            except Exception: time.sleep(3 * a + 1)
        s.src = u; s.u = r.url; s.n = int(r.headers["Content-Length"]); s.p = 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = [o, s.p + o, s.n + o][w]; return s.p
    def readinto(s, b):
        k = min(len(b), s.n - s.p)
        if k <= 0: return 0
        for a in range(6):
            try: d = urllib.request.urlopen(urllib.request.Request(s.u, headers={"Range": f"bytes={s.p}-{s.p + k - 1}"}), timeout=90).read(); break
            except Exception:
                time.sleep(3 * a + 1); s.u = urllib.request.urlopen(urllib.request.Request(s.src, method="HEAD"), timeout=60).url
        else: raise IOError(s.src)
        b[:len(d)] = d; s.p += len(d); return len(d)
def grab(z, name, out, maxs=None):
    if out.exists(): return
    x, sr = sf.read(io.BytesIO(z.read(name)), dtype="float32", always_2d=True, stop=None if maxs is None else int(maxs * 48000)); assert sr == 48000, (name, sr)
    t = out.with_suffix(".tmp"); sf.write(str(t), np.clip(soxr.resample(x.mean(1), sr, 24000, "HQ"), -1, 1), 24000, format="FLAC", subtype="PCM_16"); t.rename(out)
def speaker(i):
    p = f"p{i:03d}"; d = O / p; d.mkdir(parents=True, exist_ok=True)
    if (d / "ok").exists(): return p
    z = zipfile.ZipFile(io.BufferedReader(Remote(BASE + p + ".zip"), 1 << 22)); I = {n.split("/")[-1]: (n, z.getinfo(n).file_size) for n in z.namelist() if n.endswith(".wav")}
    grab(z, I["freeform_speech_01.wav"][0], d / "freeform_speech_01.flac", 75); grab(z, I["freeform_speech_02.wav"][0], d / "freeform_speech_02.flac", 125)
    read = sorted(n for n, (_, b) in I.items() if n.endswith("_regular.wav") and n.startswith(("rainbow", "sentences")) and 6 <= b / 48000 / 4 <= 12.5)
    for n in random.Random(f"42-{p}").sample(read, min(4, len(read))): grab(z, I[n][0], d / n.replace(".wav", ".flac"))
    (d / "ok").write_text("ok"); return p
if __name__ == "__main__":
    with cf.ThreadPoolExecutor(4) as ex:
        F = {ex.submit(speaker, i): i for i in range(1, 108)}
        for f in cf.as_completed(F):
            try: print("ok", f.result(), flush=True)
            except Exception as e: print("FAIL", F[f], repr(e), flush=True)
    print("EARS_DONE", sum(1 for _ in O.glob("*/ok")), flush=True)
