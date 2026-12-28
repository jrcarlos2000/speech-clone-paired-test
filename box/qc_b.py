"""Clone quality control, batched: Whisper medium.en word errors and WavLM speaker similarity to the reference, for genuine clips and clones. Writes qc.jsonl."""
import json, re, numpy as np, torch, soundfile as sf, librosa, jiwer, sys
from concurrent.futures import ThreadPoolExecutor
from common import *
from transformers import WhisperForConditionalGeneration, WhisperProcessor, AutoFeatureExtractor, WavLMForXVector
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", t.lower())).strip()
P = WhisperProcessor.from_pretrained("openai/whisper-medium.en"); W = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium.en", torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv"); X = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").cuda().eval()
def emb(x):
    with torch.inference_mode(): return torch.nn.functional.normalize(X(**fe(x[:160000], sampling_rate=16000, return_tensors="pt").to("cuda")).embeddings[0], dim=0).cpu().numpy()
R16 = {s: emb(librosa.resample(sf.read(str(ROOT / "refs" / f"{s}.wav"), dtype="float32")[0], orig_sr=24000, target_sr=16000)) for s in REF}; print("refs", len(R16), flush=True)
J = [(r, c) for c in ("genuine", "chatterbox", "f5", "qwen") for r in TG]; B = 64; t = time.time()
def rd(j): return sf.read(str(ROOT / "level" / f"{j[1]}__{j[0]['uid']}.wav"), dtype="float32")[0]
with open(ROOT / "qc.tmp", "w") as f, ThreadPoolExecutor(3) as ex:
    for i in range(0, len(J), B):
        b = J[i:i + B]; xs = list(ex.map(rd, b)); F = P(xs, sampling_rate=16000, return_tensors="pt").input_features.cuda().to(torch.bfloat16)
        with torch.inference_mode(): H = P.batch_decode(W.generate(F, max_new_tokens=150, num_beams=1, do_sample=False), skip_special_tokens=True)
        for (r, c), x, h in zip(b, xs, H):
            e = emb(x); others = [float(e @ R16[s]) for s in list(R16)[::11] if s != r["speaker"]]
            f.write(json.dumps(dict(split=r["split"], uid=r["uid"], speaker=r["speaker"], cls=c, dur=round(len(x) / 16000, 3), wer=jiwer.wer(norm(r["text"]), norm(h) or "x"), sim=float(e @ R16[r["speaker"]]), sim_other=float(np.mean(others)))) + "\n")
        f.flush()
        if i % 640 == 0: print("qc", i + len(b), "/", len(J), round(time.time() - t), "s", flush=True)
os.rename(ROOT / "qc.tmp", ROOT / "qc.jsonl"); print("QC_DONE", flush=True)
