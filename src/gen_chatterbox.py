"""Zero-shot clones with Chatterbox (English). Saves the waveform BEFORE the Perth watermark is applied.
usage: gen_chatterbox.py [limit]   resumable"""
import csv, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch, numpy as np, soundfile as sf
from chatterbox.tts import ChatterboxTTS
OUT = "out/chatterbox"; os.makedirs(OUT, exist_ok=True)
rows = [r for r in csv.DictReader(open("manifest.csv")) if r["role"] == "target"]
rows.sort(key=lambda r: (r["split"] != "dev-clean", int(r["speaker"]), r["uid"]))
lim = int(sys.argv[1]) if len(sys.argv) > 1 else len(rows)
m = ChatterboxTTS.from_pretrained("mps")
class Pass:
    def apply_watermark(self, w, sample_rate): return np.asarray(w)
m.watermarker = Pass()
cur = None; t0 = time.time(); done = 0
for r in rows[:lim]:
    f = f"{OUT}/{r['uid']}.wav"
    if os.path.exists(f): continue
    if cur != r["speaker"]:
        m.prepare_conditionals(f"refs/{r['speaker']}.wav", exaggeration=0.5); cur = r["speaker"]
    torch.manual_seed(int(r["uid"].replace("-", "")) % 2**31)
    w = m.generate(r["text"], exaggeration=0.5, cfg_weight=0.5).squeeze().numpy()
    sf.write(f + ".tmp.wav", w, 24000, subtype="PCM_16"); os.rename(f + ".tmp.wav", f); done += 1
    print(done, r["uid"], round(len(w) / 24000, 2), "s audio", round(time.time() - t0, 1), "s elapsed", flush=True)
print("DONE", flush=True)
