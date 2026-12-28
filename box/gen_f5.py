import sys, time, os
from common import *
from f5_tts.api import F5TTS
m = F5TTS(model="F5TTS_v1_Base", device=os.environ.get("DEV", "cuda")); t0 = time.time(); n = 0; lim = int(os.environ.get("LIM", "9999"))
for r in TG[:lim]:
    if not claim("f5", r["uid"]): continue
    ref = REF[r["speaker"]]
    w, sr, _ = m.infer(str(ROOT / "refs" / f"{r['speaker']}.wav"), ref["text"], r["text"], show_info=lambda *a: None,
                       nfe_step=32, cfg_strength=2, seed=seed(r["uid"])); save("f5", r["uid"], w, sr); n += 1
    if n % 20 == 0: print("f5", n, round((time.time() - t0) / n, 2), "s/clip", flush=True)
print("F5_DONE", n, flush=True)
