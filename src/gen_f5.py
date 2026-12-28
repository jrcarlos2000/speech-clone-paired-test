"""Zero-shot clones with F5-TTS (MLX port). Total duration = reference + genuine target duration.
usage: gen_f5.py [limit]   resumable"""
import csv, os, sys, time
import numpy as np, soundfile as sf, mlx.core as mx
from f5_tts_mlx.cfm import F5TTS
from f5_tts_mlx.utils import convert_char_to_pinyin
OUT = "out/f5"; os.makedirs(OUT, exist_ok=True)
allr = list(csv.DictReader(open("manifest.csv")))
reft = {r["speaker"]: r["text"] for r in allr if r["role"] == "ref"}
rows = [r for r in allr if r["role"] == "target"]
rows.sort(key=lambda r: (r["split"] != "dev-clean", int(r["speaker"]), r["uid"]))
lim = int(sys.argv[1]) if len(sys.argv) > 1 else len(rows)
m = F5TTS.from_pretrained("lucasnewman/f5-tts-mlx")
FPS = 24000 / 256; t0 = time.time(); done = 0
for r in rows[:lim]:
    f = f"{OUT}/{r['uid']}.wav"
    if os.path.exists(f): continue
    a, sr = sf.read(f"refs/{r['speaker']}.wav"); assert sr == 24000
    a = mx.array(a.astype(np.float32)); rms = mx.sqrt(mx.mean(mx.square(a)))
    if rms < 0.1: a = a * 0.1 / rms
    dur = int((a.shape[0] / 24000 + float(r["dur"])) * FPS)
    w, _ = m.sample(mx.expand_dims(a, 0), text=convert_char_to_pinyin([reft[r["speaker"]] + " " + r["text"]]),
                    duration=dur, steps=8, method="rk4", speed=1.0, cfg_strength=2.0, sway_sampling_coef=-1.0,
                    seed=int(r["uid"].replace("-", "")) % 2**31)
    w = w[a.shape[0]:]; mx.eval(w); w = np.array(w)
    sf.write(f + ".tmp.wav", w, 24000, subtype="PCM_16"); os.rename(f + ".tmp.wav", f); done += 1
    print(done, r["uid"], round(len(w) / 24000, 2), "s audio", round(time.time() - t0, 1), "s elapsed", flush=True)
print("DONE", flush=True)
