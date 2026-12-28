import torch, numpy as np, time, sys, itertools
from common import *
from chatterbox.tts import ChatterboxTTS
m = ChatterboxTTS.from_pretrained("cuda")
class Off:                                      # watermark is studied separately as a chain
    def apply_watermark(self, w, sample_rate): return np.asarray(w)
m.watermarker = Off(); t0 = time.time(); n = 0; cur = None
for r in TG:
    if not claim("chatterbox", r["uid"]): continue
    if cur != r["speaker"]: m.prepare_conditionals(str(ROOT / "refs" / f"{r['speaker']}.wav"), exaggeration=.5); cur = r["speaker"]
    torch.manual_seed(seed(r["uid"]))
    w = m.generate(r["text"], exaggeration=.5, cfg_weight=.5).squeeze().numpy(); save("chatterbox", r["uid"], w, m.sr); n += 1
    if n % 10 == 0: print("cbx", n, round((time.time() - t0) / n, 2), "s/clip", flush=True)
print("CBX_DONE", n, flush=True)
