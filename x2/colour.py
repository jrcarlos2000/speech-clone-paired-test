"""EXPLORATORY (see PROTOCOL-2-AMENDMENT.md): what a real loudspeaker and microphone do to the spectrum, measured from ReplayDF's played clips and their originals, applied to the LibriSpeech test sentences.
For every setup: ratio of the mean power spectra of its genuine clips after and before playing, over speech frames only (within 25 dB of the loudest frame, so that hiss in pauses does not count as gain),
smoothed over a sixth of an octave, at most 30 dB either way, made into a linear-phase filter of 1,025 taps.
  colour0-2     three setups per sentence, no echo          colourroom    the setup of colour0 after a real room from the MIT survey (the first experiment's 'measured' room for that sentence)
usage: SVD=<root with ir/ rirs/> TEST_AUDIO=. colour.py test <cls> <workers>    writes <root>/win3/test__<cls>__<name>.npy"""
import os, csv, sys, json, numpy as np, soundfile as sf; from concurrent.futures import ProcessPoolExecutor
import render as D, ir as I; C = D.C; cls = sys.argv[2]; N = 1024; F = np.fft.rfftfreq(N, 1 / 16000)
def psd(x): f = np.lib.stride_tricks.sliding_window_view(x.astype(float) / 32768, N)[::256] * np.hanning(N); q = np.abs(np.fft.rfft(f, axis=1)) ** 2; e = q.sum(1); return q[e > e.max() * 10 ** -2.5].mean(0)
def filters():
    """setup -> filter taps, from played and original genuine clips (4.04 s windows, both levelled)"""
    R = json.load(open("cache/x2/replay/rows.json")); J = json.load(open("cache/x2/replay/orig_names.json")); nm = {n: i for i, n in enumerate(J["names"])}; P, O = (np.load(f"cache/x2/win1/replay__{k}.npy", mmap_mode="r") for k in ("all__played", "orig__clean")); A, seen = {}, set()
    for i, r in enumerate(R):
        if r["label"] == "spoof" or r["original_file"] not in nm or r["recorded_file"] in seen: continue
        seen.add(r["recorded_file"]); a = A.setdefault(r["uid"], [0, 0]); a[0] = a[0] + psd(P[i]); a[1] = a[1] + psd(O[nm[r["original_file"]]])
    out = {}; lo, hi = np.searchsorted(F, F * 2 ** (-1 / 12)), np.maximum(np.searchsorted(F, F * 2 ** (1 / 12), "right"), np.searchsorted(F, F * 2 ** (-1 / 12)) + 1)
    for u, (p, o) in A.items():
        s = lambda q: np.diff(np.concatenate([[0], np.cumsum(q)])[np.stack([lo, hi])], axis=0)[0]; g = 10 * np.log10(np.maximum(s(p), 1e-18) / np.maximum(s(o), 1e-18)); g -= np.median(g[(F > 300) & (F < 3000)]); g[F < 80] = g[np.searchsorted(F, 80)]; g[F > 7600] = g[np.searchsorted(F, 7600)]
        h = np.fft.irfft(10 ** (np.clip(g, -30, 30) / 20), N); out[u] = np.concatenate([h[N // 2:], h[: N // 2 + 1]]) * np.hanning(N + 1)
    return out
G = filters() if __name__ == "__main__" else {}
def job(a):
    i, r = a; x, sr = sf.read(r["path"] if cls == "genuine" else f"cache/box/clones/{cls}/{r['uid']}.wav", dtype="float32"); x = np.round(np.clip(C.level(x, sr), -1, 1) * 32767).astype(np.float32) / 32768
    p = lambda y, j: C.fftconvolve(y, G[I.assign(G, i, j, 3)])[N // 2:][: len(y)]; return [D.i16(C.finish(p(x, j))) for j in range(3)] + [D.i16(C.finish(p(D.measured(x, r["uid"]), 0)))]
if __name__ == "__main__":
    O = D.ROOT / "win3"; O.mkdir(exist_ok=True); R = [r for r in csv.DictReader(open("manifest.csv")) if r["role"] == "target" and r["split"] == "test"]; R.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"])); np.savez(O.parent / "colour_filters.npz", **G); print(len(G), "setups", flush=True)
    with ProcessPoolExecutor(int(sys.argv[3])) as ex: Z = list(ex.map(job, enumerate(R), chunksize=8))
    [np.save(O / f"test__{cls}__{n}.npy", np.stack([z[k] for z in Z])) for k, n in enumerate(("colour0", "colour1", "colour2", "colourroom"))]; print("COLOUR", cls, len(R), flush=True)
