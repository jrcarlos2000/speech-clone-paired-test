"""Windows for the second experiment. usage: render.py ears <cls> <workers>    six everyday chains + 'measured' (MIT survey) + 'speaker' (one ReplayDF setup), after the shared high-pass
                                             render.py test <cls> <workers>    the LibriSpeech test sentences of the first experiment through three ReplayDF setups each
                                             render.py dev <cls> <workers>     training audio: the development sentences of the first experiment, six everyday chains + 'measured'
Root folder: $SVD (manifest.csv, genuine/, clones/<cls>/, rirs/, ir/). For 'test' and 'dev' the audio comes from $TEST_AUDIO/{genuine,clones} and the first experiment's manifest from $TEST_MANIFEST."""
import sys, os, csv, glob, pathlib, time; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, soundfile as sf
from concurrent.futures import ProcessPoolExecutor
HERE = pathlib.Path(__file__).resolve().parent; [sys.path.insert(0, str(p)) for p in (HERE, HERE.parent / "box") if p.exists()]
import chains as C, ir as I
from hp import highpass
N = 64600; ROOT = pathlib.Path(os.environ["SVD"]); what, cls, nw = sys.argv[1], sys.argv[2], int(sys.argv[3]); IRS = I.load(ROOT / "ir"); MIT = sorted(glob.glob(str(ROOT / "rirs/**/*.wav"), recursive=True)); EV = list(C.CHAINS)
def window(x): x = np.tile(x, N // len(x) + 1) if len(x) < N else x; s = (len(x) - N) // 2; return x[s:s + N]
i16 = lambda y: (np.clip(window(y), -1, 1) * 32767).astype(np.int16)
def measured(x, uid):                                                                              # as in box/rooms.py
    r = C.rng_for(uid, "measured"); h, sr = sf.read(MIT[r.integers(len(MIT))], dtype="float32"); h = h if h.ndim == 1 else h.mean(1); h = C.librosa.resample(h, orig_sr=sr, target_sr=C.SR) if sr != C.SR else h
    p = int(np.abs(h).argmax()); return C.fftconvolve(x, h[max(0, p - 16):])[: len(x)]
def ears(a):
    i, u = a; p = ROOT / ("genuine" if cls == "genuine" else f"clones/{cls}") / (u + (".flac" if cls == "genuine" else ".wav"))
    t = time.time()
    while not p.exists():
        if time.time() - t > 3600: raise RuntimeError(f"never appeared: {p}")
        time.sleep(2)
    x, sr = sf.read(str(p), dtype="float32"); x = C.level(highpass(x, sr), sr); sf.write(str(ROOT / "level" / f"{cls}__{u}.wav"), x, C.SR, subtype="PCM_16")
    return [i16(x if k == "clean" else C.finish(C.CHAINS[k](x, u))) for k in EV] + [i16(C.finish(measured(x, u))), i16(C.finish(I.play(x, IRS[I.assign(IRS, i)])))]
def test(a):
    i, r = a; T = pathlib.Path(os.environ["TEST_AUDIO"]); x, sr = sf.read(str(T / r["path"]) if cls == "genuine" else str(T / f"cache/box/clones/{cls}/{r['uid']}.wav"), dtype="float32"); x = C.level(x, sr)
    x = np.round(np.clip(x, -1, 1) * 32767).astype(np.float32) / 32768                              # the first experiment stored levelled clips as 16-bit files
    return [i16(C.finish(I.play(x, IRS[I.assign(IRS, i, j, 3)]))) for j in range(3)]
def dev(a):
    i, r = a; T = pathlib.Path(os.environ["TEST_AUDIO"]); x, sr = sf.read(str(T / r["path"]) if cls == "genuine" else str(T / f"cache/box/clones/{cls}/{r['uid']}.wav"), dtype="float32"); x = C.level(x, sr); u = r["uid"]
    return [i16(x if k == "clean" else C.finish(C.CHAINS[k](x, u))) for k in EV] + [i16(C.finish(measured(x, u)))]
if __name__ == "__main__":
    [(ROOT / d).mkdir(exist_ok=True) for d in ("win", "level", "done")]; t = time.time(); print(len(IRS), "setups,", len(MIT), "MIT responses", flush=True)
    R = [r for r in csv.DictReader(open(ROOT / "manifest.csv" if what == "ears" else os.environ["TEST_MANIFEST"])) if r["role"] == "target" and r["split"] == what]; R.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"]))
    if what != "test" and not MIT: sys.exit("no MIT responses")
    with ProcessPoolExecutor(nw) as ex: O = list(ex.map(dict(ears=ears, test=test, dev=dev)[what], [(i, r["uid"] if what == "ears" else r) for i, r in enumerate(R)], chunksize=4))
    for k, n in enumerate(dict(ears=EV + ["measured", "speaker"], dev=EV + ["measured"], test=["speaker0", "speaker1", "speaker2"])[what]):
        f = ROOT / "win" / f"{what}__{cls}__{n}.npy"; np.save(str(f) + ".tmp.npy", np.stack([o[k] for o in O])); os.rename(str(f) + ".tmp.npy", f)
    (ROOT / "done" / f"render_{what}_{cls}").write_text("ok"); print("RENDER_DONE", what, cls, len(R), round(time.time() - t), "s", flush=True)
