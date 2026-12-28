import torch, time, os
from common import *
from qwen_tts import Qwen3TTSModel
dev = os.environ.get("DEV", "cuda:0"); lim = int(os.environ.get("LIM", "9999")); B = int(os.environ.get("B", "12"))
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map=dev, dtype=torch.float32 if dev == "cpu" else torch.bfloat16)
spk = {}; [spk.setdefault(r["speaker"], []).append(r) for r in TG[:lim]]; S = list(spk.values()); t0 = time.time(); n = 0
for i in range(0, len(S), max(1, B // 6)):
    b = [r for s in S[i:i + max(1, B // 6)] for r in s if claim("qwen", r["uid"])]
    if not b: continue
    P = {s: m.create_voice_clone_prompt(ref_audio=str(ROOT / "refs" / f"{s}.wav"), ref_text=REF[s]["text"])[0] for s in {r["speaker"] for r in b}}
    torch.manual_seed(seed(b[0]["uid"]))
    ws, sr = m.generate_voice_clone(text=[r["text"] for r in b], language=["English"] * len(b), voice_clone_prompt=[P[r["speaker"]] for r in b], max_new_tokens=400)
    for r, w in zip(b, ws): save("qwen", r["uid"], w, sr)
    n += len(b); print("qwen", n, round((time.time() - t0) / n, 2), "s/clip", flush=True)
print("QWEN_DONE", n, flush=True)
