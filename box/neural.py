"""Neural chains, applied to every class: encodec (6 kbps), vocos (mel -> vocoder copy-synthesis), perth (watermark).
usage: neural.py <encodec|vocos|perth>. Reads level/, writes win/ and feat/ in TG order."""
import sys, numpy as np, torch, librosa, soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from common import *; import chains as C, feats as FT
from detectors import window
k = sys.argv[1]; dev = os.environ.get("DEV", "cuda")
if k == "encodec":
    from transformers import EncodecModel; m = EncodecModel.from_pretrained("facebook/encodec_24khz").to(dev).eval()
    def f(x): return m(torch.from_numpy(x)[None, None].to(dev), bandwidth=6.0).audio_values[0, 0].float().cpu().numpy()
    def batched(xs, B=32):                                      # the 24 kHz model is causal, so right padding cannot change earlier samples
        o = [None] * len(xs); ix = np.argsort([len(x) for x in xs])
        for i in range(0, len(ix), B):
            b = ix[i:i + B]; X = np.zeros((len(b), 1, len(xs[b[-1]])), np.float32)
            for j, q in enumerate(b): X[j, 0, :len(xs[q])] = xs[q]
            Y = m(torch.from_numpy(X).to(dev), bandwidth=6.0).audio_values[:, 0].float().cpu().numpy()
            for j, q in enumerate(b): o[q] = Y[j, :len(xs[q])]
        return o
elif k == "vocos":
    from vocos import Vocos; m = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()
    def f(x): return m(torch.from_numpy(x)[None].to(dev))[0].float().cpu().numpy()
else:
    import perth; m = perth.PerthImplicitWatermarker(device=dev)
    def f(x): return m.apply_watermark(x, sample_rate=24000)
SP = {}; [SP.setdefault(r["split"], []).append(r["uid"]) for r in TG]; CL = os.environ.get("CLS", "genuine,chatterbox,f5,qwen").split(",")
def pre(a): x, _ = sf.read(str(ROOT / "level" / f"{a[0]}__{a[1]}.wav"), dtype="float32"); return librosa.resample(x, orig_sr=16000, target_sr=24000, res_type="soxr_hq")
def post(y): w = window(C.level(np.asarray(y, np.float32), 24000)); return (np.clip(w, -1, 1) * 32767).astype(np.int16), FT.feats(w)
with torch.inference_mode(), ThreadPoolExecutor(4) as ex:
    for c in CL:
        for s, U in SP.items():
            n = f"{s}__{c}__{k}.npy"
            if (ROOT / "win" / n).exists(): continue
            xs = list(ex.map(pre, [(c, u) for u in U])); ys = batched(xs) if k == "encodec" else [f(x) for x in xs]; O = list(ex.map(post, ys))
            np.save(ROOT / "tmp" / n, np.stack([o[0] for o in O])); os.rename(ROOT / "tmp" / n, ROOT / "win" / n); np.save(ROOT / "feat" / f"{s}__{c}__{k}.npy", np.stack([o[1] for o in O]))
print("NEURAL_DONE", k, flush=True)
