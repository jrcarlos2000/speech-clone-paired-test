"""Clone quality control: Whisper WER (genuine and clones) and speaker similarity to the reference (ECAPA)."""
import json, re, numpy as np, torch, torchaudio, soundfile as sf, librosa
from common import *
from faster_whisper import WhisperModel; import jiwer
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", t.lower())).strip()
W = WhisperModel("medium.en", device="cuda", compute_type="float16")
from transformers import AutoFeatureExtractor, WavLMForXVector
fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv"); X = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to("cuda").eval()
def emb(x):
    with torch.inference_mode(): return torch.nn.functional.normalize(X(**fe(x[:160000], sampling_rate=16000, return_tensors="pt").to("cuda")).embeddings[0], dim=0).cpu().numpy()
R16 = {s: emb(librosa.resample(sf.read(str(ROOT / "refs" / f"{s}.wav"), dtype="float32")[0], orig_sr=24000, target_sr=16000)) for s in REF}
with open(ROOT / "qc.jsonl", "w") as f:
    for r in TG:
        for c in ("genuine", "chatterbox", "f5", "qwen"):
            x, _ = sf.read(str(ROOT / "level" / f"{c}__{r['uid']}.wav"), dtype="float32"); seg, _ = W.transcribe(x, language="en", beam_size=1, condition_on_previous_text=False)
            h = " ".join(s.text for s in seg); e = emb(x); others = [float(e @ R16[s]) for s in list(R16)[::11] if s != r["speaker"]]
            f.write(json.dumps(dict(split=r["split"], uid=r["uid"], speaker=r["speaker"], cls=c, dur=round(len(x) / 16000, 3), wer=jiwer.wer(norm(r["text"]), norm(h) or "x"), sim=float(e @ R16[r["speaker"]]), sim_other=float(np.mean(others)))) + "\n")
print("QC_DONE", flush=True)
