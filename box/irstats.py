"""Which measured impulse response each sentence drew, with its reverberation time (Schroeder, T20) and direct-to-reverberant ratio. Writes ir.csv."""
import glob, csv, numpy as np, soundfile as sf
from common import *; import chains as C
SR = C.SR; IR = sorted(glob.glob(str(ROOT / "rirs/**/*.wav"), recursive=True)); S = {}
def stats(f):
    h, sr = sf.read(f, dtype="float32"); h = h if h.ndim == 1 else h.mean(1)
    if sr != SR: h = C.librosa.resample(h, orig_sr=sr, target_sr=SR)
    p = int(np.abs(h).argmax()); h = h[max(0, p - 16):].astype(np.float64); d = 16 + int(.0025 * SR); e = np.cumsum(h[::-1] ** 2)[::-1]; L = 10 * np.log10(e / e[0] + 1e-15)
    a, b = np.argmax(L <= -5), np.argmax(L <= -25); t60 = 60 / 20 * (b - a) / SR if b > a else np.nan
    return round(10 * np.log10((h[:d] ** 2).sum() / max((h[d:] ** 2).sum(), 1e-12)), 2), round(t60, 3), round(10 * np.log10((h[:16 + int(.05 * SR)] ** 2).sum() / max((h[16 + int(.05 * SR):] ** 2).sum(), 1e-12)), 2)
w = csv.writer(open(ROOT / "ir.csv", "w")); w.writerow("split uid ir drr t60 c50 syn_t60 syn_drr".split())
for r in TG:
    i = int(C.rng_for(r["uid"], "measured").integers(len(IR))); S.setdefault(i, stats(IR[i])); g = C.rng_for(r["uid"], "room"); rt = g.uniform(.25, .6); g.standard_normal(int(rt * SR)); w.writerow([r["split"], r["uid"], os.path.basename(IR[i]) if 0 else i, *S[i], round(rt, 3), round(g.uniform(3, 9), 2)])
print(len(S), "responses used", np.nanpercentile([v[0] for v in S.values()], [5, 25, 50, 75, 95]).round(1), np.nanpercentile([v[1] for v in S.values()], [5, 25, 50, 75, 95]).round(2))
