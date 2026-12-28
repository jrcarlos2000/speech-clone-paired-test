"""Confounded training. usage: train.py <aasist|xlsr> <shard> <nshards>
Training clips (dev split) follow genuine->A, clone->B with probability rho, else the opposite. Allocation is fixed per run.
Fixed schedule, no early stopping, no test-based choice. Saves test and vctk scores for both chains and every class."""
import sys, itertools, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *; import detectors as D
arch, sh, nsh = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); CL = ("genuine", "chatterbox", "f5", "qwen")
PAIRS = [("mp3", "opus"), ("clean", "room"), ("clean", "phone")]
RHO = (.95, .5, 1.0); SEEDS = (0, 1, 2)
torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True
EP, LR, BS = (6, 1e-4, 32) if arch == "aasist" else (3, 3e-5, 32)
class SSLNet(nn.Module):
    def __init__(s):
        super().__init__(); from transformers import Wav2Vec2Model
        s.m = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m", layerdrop=0., mask_time_prob=0.); s.m.freeze_feature_encoder(); s.fc = nn.Linear(1024, 2)
    def forward(s, x): x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5); return s.fc(s.m(x).last_hidden_state.mean(1).float())
def build():
    if arch == "aasist": m = D.AASIST().m; return m, lambda x: m(x)[1][:, [1, 0]]          # reorder to [genuine, clone]
    m = SSLNet(); return m, m
W = {(s, c, k): np.load(ROOT / "win" / f"{s}__{c}__{k}.npy", mmap_mode="r") for s in ("dev", "test", "vctk") for c in CL for k in {x for p in PAIRS for x in p}}
# primary conditions (.95 and .5) for every pair and seed first, then 1.0, then the extra points
runs = sorted(itertools.product(SEEDS, PAIRS, RHO), key=lambda r: (r[2] not in (.95, .5), RHO.index(r[2]) if r[2] not in (.95, .5) else 0))[sh::nsh]; out = ROOT / "train" / arch; out.mkdir(parents=True, exist_ok=True)
for seed, (A, B), rho in runs:
    f = out / f"{A}-{B}__rho{rho}__s{seed}.npz"
    if f.exists(): continue
    t = time.time(); g = np.random.default_rng([seed, int(rho * 100), PAIRS.index((A, B))]); torch.manual_seed(seed)
    X, Y = [], []
    for c in CL:
        n = len(W["dev", c, A]); conf = np.zeros(n, bool); conf[g.permutation(n)[: round(rho * n)]] = True     # exact share, not a coin flip
        main, alt = (A, B) if c == "genuine" else (B, A); a, b = W["dev", c, main], W["dev", c, alt]
        X.append(np.where(conf[:, None], a, b)); Y.append(np.full(n, int(c != "genuine")))
    X = torch.from_numpy(np.concatenate(X)); Y = torch.from_numpy(np.concatenate(Y)); m, fw = build(); m.cuda().train()
    hd = {id(p) for p in m.fc.parameters()} if arch == "xlsr" else set(); P = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([dict(params=[p for p in P if id(p) not in hd], lr=LR)] + ([dict(params=[p for p in P if id(p) in hd], lr=1e-3)] if hd else []), weight_decay=1e-4); w = torch.tensor([3., 1.], device="cuda"); amp = True
    N = len(Y); T = EP * (N // BS); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 50) * max(.02, 1 - i / T)); L = []
    for ep in range(EP):
        for ix in torch.from_numpy(g.permutation(N)[: N // BS * BS]).view(-1, BS):
            x = X[ix].cuda(non_blocking=True).float() / 32767
            with torch.autocast("cuda", torch.bfloat16, enabled=amp): z = fw(x)
            l = F.cross_entropy(z.float(), Y[ix].cuda(), weight=w); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sched.step(); L.append(l.item())
    m.eval(); R = {}
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
        for s in ("test", "vctk"):
            for c in CL:
                for k in (A, B):
                    a = W[s, c, k]; z = torch.cat([fw(torch.from_numpy(np.array(a[i:i + 64])).cuda().float() / 32767).float() for i in range(0, len(a), 64)]); R[f"{s}__{c}__{k}"] = (z[:, 1] - z[:, 0]).cpu().numpy()
    np.savez(f, loss=np.array(L), **R); del m, opt; torch.cuda.empty_cache(); print("TRAINED", arch, A, B, rho, seed, "loss by epoch", [round(float(np.mean(L[i:i + N // BS])), 3) for i in range(0, len(L), N // BS)], round(time.time() - t), "s", flush=True)
print("TRAIN_DONE", arch, sh, flush=True)
