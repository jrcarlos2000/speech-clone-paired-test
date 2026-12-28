"""Implementation check, part 2: the same 1,000 In-the-Wild clips at full length (no window, no repetition), one at a time. Writes score_itw_full/<det>__{genuine,fake}.npy + lengths."""
import sys; src = open("itw_check.py").read(); exec(src[:src.index("for lab, name in")]); import torch, detectors as D
O = ROOT / "score_itw_full"; O.mkdir(exist_ok=True); X = {}
def full(n): x, sr = sf.read(io.BytesIO(member(I[n])), dtype="float32"); x = x if x.ndim == 1 else x.mean(1); return x if sr == 16000 else C.librosa.resample(x, orig_sr=sr, target_sr=16000)
for lab, name in (("bona-fide", "genuine"), ("spoof", "fake")):
    F = sorted(r["file"] for r in meta if r["label"] == lab); F = [F[k] for k in g.permutation(len(F))[:500]]
    with ThreadPoolExecutor(8) as ex: X[name] = list(ex.map(full, F))
    np.save(O / f"len__{name}.npy", [len(x) / 16000 for x in X[name]])
print("LOADED", flush=True)
for d in sys.argv[1].split(","):
    t = time.time(); m = D.load(d).cuda()
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for name, L in X.items(): np.save(O / f"{d}__{name}.npy", np.concatenate([m(torch.from_numpy(x[: 16000 * 20])[None].cuda())[0].float().cpu().numpy() for x in L]))
    print("FULL", d, round(time.time() - t), "s", flush=True); del m; torch.cuda.empty_cache()
