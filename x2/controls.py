"""Exploratory controls, written after the first EARS scores showed that most clean genuine EARS speech is flagged at the LibriSpeech threshold. No tests.
Question: does that come from our own 80 Hz high-pass (applied to EARS, never to LibriSpeech), from the silent background of the anechoic chamber, or from the speech itself?
usage: SVD=cache/x2/root OUTW=<folder> controls.py ears genuine <workers>    run from the study folder; the first two words only satisfy render.py's argument parsing
Writes  ctl__ears__raw (EARS genuine without the high-pass)   ctl__ears__noise40, ctl__ears__noise30 (EARS genuine with pink noise 40 or 30 dB below the speech)   ctl__test__hp (LibriSpeech test genuine with the high-pass)"""
import os, sys, csv, pathlib, numpy as np, soundfile as sf; from concurrent.futures import ProcessPoolExecutor
import render as D; C = D.C; from hp import highpass; K = lambda r: (int(r["speaker"]), r["uid"]); rows = lambda p, s: sorted([r for r in csv.DictReader(open(p)) if r["role"] == "target" and r["split"] == s], key=K)
def pink(n, g): f = np.fft.rfftfreq(n, 1 / C.SR); w = g.standard_normal(len(f)) + 1j * g.standard_normal(len(f)); w[1:] /= np.sqrt(f[1:]); w[0] = 0; y = np.fft.irfft(w, n); return y / np.sqrt(np.mean(y ** 2))
def ears(u):
    x, sr = sf.read(str(D.ROOT / f"genuine/{u}.flac"), dtype="float32"); y = C.level(highpass(x, sr), sr); r = np.sqrt(np.mean(y ** 2)); p = pink(len(y), C.rng_for(u, "control"))
    return [D.i16(C.level(x, sr))] + [D.i16(C.finish((y + p * r * 10 ** (-s / 20)).astype(np.float32))) for s in (40, 30)]
def test(r): x, sr = sf.read(r["path"], dtype="float32"); return D.i16(C.level(highpass(x, sr), sr))
if __name__ == "__main__":
    O = pathlib.Path(os.environ["OUTW"]); O.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[3])) as ex:
        E = list(ex.map(ears, [r["uid"] for r in rows(D.ROOT / "manifest.csv", "ears")], chunksize=8)); [np.save(O / f"ctl__ears__{n}.npy", np.stack([e[i] for e in E])) for i, n in enumerate(("raw", "noise40", "noise30"))]
        T = list(ex.map(test, rows("manifest.csv", "test"), chunksize=8)); np.save(O / "ctl__test__hp.npy", np.stack(T)); print("controls", len(E), len(T))
