"""Exploratory room chains, all classes: 'reverb' and 'noise' (the two halves of the room chain, same random draws) and 'measured'
(a real impulse response from the MIT survey, Traer & McDermott 2016, no noise). usage: rooms.py <workers>. Reads level/, writes win/."""
import sys, glob, numpy as np, soundfile as sf, os
os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import fftconvolve
from common import *; import chains as C
from detectors import window
SR = C.SR; IR = sorted(glob.glob(str(ROOT / "rirs/**/*.wav"), recursive=True)); K = ("reverb", "noise", "measured")
def parts(x, uid):                                                              # identical draws, in the same order, as chains.c_room
    r = C.rng_for(uid, "room"); rt = r.uniform(.25, .6); n = int(rt * SR); t = np.arange(n) / SR
    h = r.standard_normal(n) * np.exp(-6.9 * t / rt); h[: int(.002 * SR)] = 0; h *= 10 ** (-r.uniform(3, 9) / 20) / np.sqrt((h ** 2).sum()); h[0] = 1
    y = fftconvolve(x, h)[: len(x)]; w = np.fft.rfft(r.standard_normal(len(y))); f = np.maximum(np.arange(len(w)), 1); nz = np.fft.irfft(w / np.sqrt(f), len(y)); snr = r.uniform(15, 25)
    add = lambda z: z + nz * np.sqrt((z ** 2).mean() / (nz ** 2).mean() / 10 ** (snr / 10))
    return y, add(x), add(y)
def measured(x, uid):
    r = C.rng_for(uid, "measured"); h, sr = sf.read(IR[r.integers(len(IR))], dtype="float32"); h = h if h.ndim == 1 else h.mean(1)
    if sr != SR: h = C.librosa.resample(h, orig_sr=sr, target_sr=SR)
    p = int(np.abs(h).argmax()); return fftconvolve(x, h[max(0, p - 16):])[: len(x)]
def job(a):
    c, u = a; x, _ = sf.read(str(ROOT / "level" / f"{c}__{u}.wav"), dtype="float32"); a, b, both = parts(x, u)
    return [(np.clip(window(C.finish(y)), -1, 1) * 32767).astype(np.int16) for y in (a, b, measured(x, u))], (np.clip(window(C.finish(both)), -1, 1) * 32767).astype(np.int16)
if __name__ == "__main__":
    print(len(IR), "impulse responses"); SP = {}; [SP.setdefault(r["split"], []).append(r["uid"]) for r in TG]; t = time.time()
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for c in ("genuine", "qwen", "chatterbox", "f5"):
            while not (ROOT / "done" / f"render_{c}").exists(): time.sleep(3)
            for s, U in SP.items():
                O = list(ex.map(job, [(c, u) for u in U], chunksize=8))
                if s == "dev": R = np.load(ROOT / "win" / f"dev__{c}__room.npy", mmap_mode="r"); print(c, "halves recombined vs room chain, max sample difference", max(int(np.abs(O[i][1].astype(int) - R[i]).max()) for i in range(0, len(O), 20)), flush=True)
                for j, k in enumerate(K): n = f"{s}__{c}__{k}.npy"; np.save(ROOT / "tmp" / n, np.stack([o[0][j] for o in O])); os.rename(ROOT / "tmp" / n, ROOT / "win" / n)   # never half-written in win/
    print("ROOMS_DONE", round(time.time() - t), "s", flush=True)
