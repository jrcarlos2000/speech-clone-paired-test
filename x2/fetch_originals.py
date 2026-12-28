"""Unplayed originals of the genuine ReplayDF clips (M-AILABS, public). Reads the corpus archive as a stream, keeps the 4.04 s window of each needed file and nothing else.
usage: fetch_originals.py <en_US|en_UK> <meta.json> <out dir>"""
import sys, io, json, tarfile, time, urllib.request, pathlib, numpy as np, soundfile as sf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "box")); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import chains as C; from fetch_replay import window
P, META, O = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]); U = f"https://ics.tau-ceti.space/data/Training/stt_tts/{P}.tgz"
need = sorted({r["original_file"] for r in json.load(open(META)) if r["language"] == "en" and r["label"] != "spoof" and r["original_file"].startswith(P)}); left = set(need); W = {}
class Web(io.RawIOBase):
    """Sequential reader that resumes after a dropped connection."""
    def __init__(s): s.p = 0; s.r = None
    def readable(s): return True
    def readinto(s, b):
        for a in range(30):
            try:
                if s.r is None: s.r = urllib.request.urlopen(urllib.request.Request(U, headers={"Range": f"bytes={s.p}-"}), timeout=60)
                d = s.r.read(len(b))
                if d or s.p >= s.n: b[:len(d)] = d; s.p += len(d); return len(d)
                s.r = None
            except Exception as e: s.r = None; print("retry", s.p, repr(e)[:100], flush=True); time.sleep(min(60, 3 * a + 2))
        raise IOError("gave up")
w = Web(); w.n = int(urllib.request.urlopen(urllib.request.Request(U, method="HEAD"), timeout=60).headers["Content-Length"]); t = time.time(); k = 0
T = tarfile.open(fileobj=io.BufferedReader(w, 1 << 20), mode="r|gz")
for m in T:
    k += 1; n = m.name.lstrip("./")
    if k % 5000 == 0: print(k, "members", len(W), "/", len(need), round(w.p / 1e6), "MB", round(time.time() - t), "s", flush=True)
    if n in left and m.isfile():
        x, sr = sf.read(io.BytesIO(T.extractfile(m).read()), dtype="float32", always_2d=True); y = C.level(x.mean(1), sr); W[n] = ((np.clip(window(y), -1, 1) * 32767).astype(np.int16), len(y) / C.SR); left.discard(n)
        if not left: break
np.savez(O / f"orig_{P}.npz", names=np.array(sorted(W)), win=np.stack([W[n][0] for n in sorted(W)]), dur=np.array([W[n][1] for n in sorted(W)])); print("ORIG_DONE", P, len(W), "/", len(need), "missing", sorted(left)[:5], flush=True)
