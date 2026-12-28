"""Impulse responses of the 109 ReplayDF setups: loudspeaker, room and microphone together, measured by a sine sweep. Kept: 5 ms before to 1 s after the strongest peak, with a fade over the last 0.2 s.
A setup is left out if the second after that still holds more than 1% (-20 dB) of the kept energy, because then the measurement is mostly noise."""
import glob, os, pathlib, numpy as np, soundfile as sf, librosa
from scipy.signal import fftconvolve
SR = 16000
def load(folder):
    out = {}
    for f in sorted(glob.glob(str(pathlib.Path(folder) / "*.wav"))):
        h, sr = sf.read(f, dtype="float32", always_2d=True); h = librosa.resample(h.mean(1), orig_sr=sr, target_sr=SR, res_type="soxr_hq"); p = int(np.abs(h).argmax()); k = h[max(0, p - 80): p + SR].astype(np.float64)
        if (h[p + SR: p + 2 * SR] ** 2).sum() > .01 * (k ** 2).sum(): continue
        w = np.ones(len(k)); w[-3200:] = .5 + .5 * np.cos(np.linspace(0, np.pi, 3200)); w[:40] = np.linspace(0, 1, 40); out[os.path.basename(f)[:-4]] = k * w / np.sqrt((k ** 2).sum())
    return out
def order(names): return [sorted(names)[i] for i in np.random.default_rng(42).permutation(len(names))]
def assign(names, i, j=0, draws=1): o = order(names); return o[(i * draws + j) % len(o)]                 # sentence i, draw j: neighbours (same speaker) get different setups
def play(x, h): p = int(np.abs(h).argmax()); return fftconvolve(x, h)[p - min(p, 80): ][: len(x)]
def drr(h): p = int(np.abs(h).argmax()); d = (h[max(0, p - 40): p + 40] ** 2).sum(); return float(10 * np.log10(d / max((h ** 2).sum() - d, 1e-12)))
