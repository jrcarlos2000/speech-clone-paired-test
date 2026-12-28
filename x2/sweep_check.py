"""EXPLORATORY: why ReplayDF's published impulse responses lack the upper band. Rebuilds every RIR.wav from the sweep and its recording, then divides by the energy of the sweep and compares both versions with the loudspeaker colour measured from the played clips.
usage: sweep_check.py <folder with <uid>_rec_sine_sweep.wav and one _sine_sweep.wav> [colour_filters.npz]    writes results/x2_sweep.json"""
import sys, json, pathlib, numpy as np, soundfile as sf; from scipy.fft import rfft, irfft, next_fast_len as nf, rfftfreq; from concurrent.futures import ProcessPoolExecutor
D = pathlib.Path(sys.argv[1]); IR = pathlib.Path("cache/x2/replay/ir"); CF = sys.argv[2] if len(sys.argv) > 2 else "cache/x2/train/colour_filters.npz"; SR = 22050; U = sorted(f.stem for f in IR.glob("*.wav"))
rd = lambda f: sf.read(f, always_2d=True)[0].mean(1); s = rd(next(D.glob("*[0-9a-f]_sine_sweep.wav"))); E = [200 * 2 ** (i / 3) for i in range(16)]   # third octaves from 200 Hz to 6.4 kHz
band = lambda P, f: np.array([10 * np.log10(P[(f >= a) & (f < b)].mean() + 1e-30) for a, b in zip(E, E[1:])]); mid = np.array(E[:-1]) * 2 ** (1 / 6); IN = mid < 3600; UP = mid > 4200
def one(u):
    r, h = rd(D / f"{u}_rec_sine_sweep.wav"), rd(IR / f"{u}.wav"); n = nf(len(r) + len(s) + len(h)); f = rfftfreq(n, 1 / SR); G = rfft(r, n) * np.conj(rfft(s, n)); c = irfft(G * np.conj(rfft(h, n)), n); g = irfft(G, n); sim = float(abs(c).max() / np.sqrt((g ** 2).sum() * (h ** 2).sum()))
    p = int(abs(h).argmax()); k = h[max(0, p - 110): p + SR]; m = nf(len(k)); H = abs(rfft(k, m)) ** 2; S2 = abs(rfft(s, n)) ** 2; fm = rfftfreq(m, 1 / SR); return sim, band(H, fm), band(H, fm) - 2 * band(S2, f)
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: Z = list(ex.map(one, U, chunksize=4))
    C = np.load(CF); fc = rfftfreq(8192, 1 / 16000); col = {u: band(abs(rfft(C[u], 8192)) ** 2, fc) for u in C.files}; J = [i for i, u in enumerate(U) if u in col]; X = np.array([col[U[i]] for i in J]); cen = lambda M: M - M[:, (mid > 300) & (mid < 3000)].mean(1, keepdims=True); X = cen(X)
    n = nf(4 * len(s)); S2 = abs(rfft(s, n)) ** 2; sb = band(S2, rfftfreq(n, 1 / SR)); sb -= sb[IN].mean(); out = dict(setups=len(U), compared=len(J), rebuilt_similarity_min=min(z[0] for z in Z), third_octaves_hz=[round(float(m)) for m in mid], sweep_energy_db=[round(float(v), 1) for v in sb])
    for name, k in (("published", 1), ("corrected", 2)):
        Y = cen(np.array([Z[i][k] for i in J])); d = Y - X; out[name] = dict(minus_recordings_db=[round(float(v), 1) for v in np.median(d, 0)], typical_error_in_band_db=float(np.median(np.abs(d[:, IN]).mean(1))), slope_db_per_octave=float(np.median([np.polyfit(np.log2(mid[IN]), q[IN], 1)[0] for q in d])))
    json.dump(out, open("results/x2_sweep.json", "w"), indent=1); print(json.dumps(out))
