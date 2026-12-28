"""Second experiment: genuine speech from EARS (anechoic, 107 speakers), not in the public detectors' training list.
Per speaker: one unscripted reference (8 to 15 s, preferably above 11), four unscripted targets (5 to 11 s) and two read targets (5 to 14 s). Unscripted speech is cut only inside pauses.
Writes <root>/{manifest.csv, genuine/*.flac, refs/*.wav}. usage: make_manifest.py <ears dir> <root> [--partial]"""
import sys, csv, json, random, pathlib, numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt
from hp import highpass
E, R = map(pathlib.Path, sys.argv[1:3]); SR = 24000; H = 240; [(R / d).mkdir(parents=True, exist_ok=True) for d in ("genuine", "refs")]
TX = json.load(open(E / "transcripts.json")); ST = json.load(open(E / "speaker_statistics.json")); rows = []; short = []
BAND = butter(4, [150, 7000], "bandpass", fs=SR, output="sos")
def loud(x): x = sosfiltfilt(BAND, x); return 20 * np.log10(np.sqrt((x[: len(x) // H * H].reshape(-1, H) ** 2).mean(1)) + 1e-9)     # level in the speech band, 10 ms frames
def quiet(x):
    """Pauses of at least 0.2 s, 30 dB under the loud parts: list of (first, last) frame."""
    e = loud(x); q = np.r_[False, e < np.percentile(e, 95) - 30, False].astype(int); a, b = np.flatnonzero(np.diff(q) == 1), np.flatnonzero(np.diff(q) == -1)
    return [(i, j) for i, j in zip(a, b) if j - i >= 20]
def cuts(f, lo, hi):
    """Every stretch from one pause to another with lo..hi seconds of speech, no inner pause above 1 s, at least 1.5 words a second and a mean word confidence of 0.7."""
    x, sr = sf.read(str(f), dtype="float32"); assert sr == SR; W = json.load(open(f.with_suffix(".json"))); q = quiet(x); o = []
    for i, (_, s) in enumerate(q):
        for j in range(i + 1, len(q)):
            d = (q[j][0] - s) / 100
            if d > hi: break
            if d < lo or max([b - a for a, b in q[i + 1:j]], default=0) > 100: continue
            w = [v for v in W if s / 100 - .1 <= (v[0] + v[1]) / 2 <= q[j][0] / 100 + .1]
            if len(w) >= 1.5 * d and np.mean([v[3] for v in w]) >= .7: o.append((s, q[j][0], "".join(v[2] for v in w).replace(" -", "-").strip()))
    return x, o
def take(x, a, b): return x[max(0, a * H - H * 8): b * H + H * 8]                                  # 80 ms of the pause on each side
for i in range(1, 108):
    p = f"p{i:03d}"; d = E / p
    if "--partial" in sys.argv and not all((d / f"freeform_speech_0{k}.json").exists() for k in (1, 2)): continue
    g = random.Random(f"42-{p}"); spk = str(9000 + i); x, c = cuts(d / "freeform_speech_01.flac", 8, 15); long = [u for u in c if u[1] - u[0] > 1100]
    if not c: short.append((p, "no reference")); continue
    a, b, t = g.choice(long or c); sf.write(str(R / f"refs/{spk}.wav"), highpass(take(x, a, b), SR), SR, subtype="PCM_16")
    x, c = cuts(d / "freeform_speech_02.flac", 5, 11); g.shuffle(c); pick = []
    for u in c:
        if len(pick) < 4 and all(u[1] <= v[0] or u[0] >= v[1] for v in pick): pick.append(u)
    T = [("unscripted", take(x, u[0], u[1]), u[2]) for u in pick]; read = []
    for f in sorted(d.glob("*_regular.flac")):
        y, _ = sf.read(str(f), dtype="float32"); q = loud(y); on = np.flatnonzero(q > np.percentile(q, 95) - 30)
        if 500 <= on[-1] - on[0] <= 1400: read.append(("read", take(y, on[0], on[-1]), TX[f.stem]))
    g.shuffle(read); T += read[:2]
    if len(T) < 6: short.append((p, len(pick), len(read)))
    rows.append(dict(split="ears", subset="reference", speaker=spk, sex=ST[p]["gender"][:1].upper(), role="ref", uid=f"{spk}-00", same_chapter=1, dur=round((b - a) / 100, 2), text=t))
    for k, (s, y, tx) in enumerate(T, 1):
        u = f"{spk}-{k:02d}"; sf.write(str(R / f"genuine/{u}.flac"), y, SR, subtype="PCM_16"); rows.append(dict(split="ears", subset=s, speaker=spk, sex=ST[p]["gender"][:1].upper(), role="target", uid=u, same_chapter=1, dur=round(len(y) / SR, 2), text=tx))
w = csv.DictWriter(open(R / "manifest.csv", "w"), rows[0].keys()); w.writeheader(); w.writerows(rows); t = [r for r in rows if r["role"] == "target"]
print(len({r["speaker"] for r in t}), "speakers", len(t), "targets", {s: sum(r["subset"] == s for r in t) for s in ("unscripted", "read")}, "median s", np.median([r["dur"] for r in t]), "reference s", np.percentile([r["dur"] for r in rows if r["role"] == "ref"], [0, 50, 100]), "short:", short)
