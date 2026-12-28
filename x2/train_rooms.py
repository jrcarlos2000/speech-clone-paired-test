"""Real networks trained with and without rooms (hypothesis X7). usage: train_rooms.py <shard> <nshards>    env DEADLINE: unix time after which no new run starts
XLS-R-300M is fine-tuned on the development sentences kept in the first experiment (413 of 438 per class, as for the probe). In every epoch each clip is heard through one chain, drawn at random from the arm's list, so all arms see the
same number of clips and steps, in the same order, from the same starting weights. Fixed schedule, no early stopping, nothing chosen on test data.
  clean    clean audio only            noroom   clean, pipeline, mp3, opus, phone            six   noroom + the simulated room            mit   noroom + real rooms from the MIT survey (none is a ReplayDF setup)
Block 'all': the three cloning systems in training, five seeds, scored on ReplayDF (other synthesis systems, other speakers, really played). Block 'hold': one system left out and tested, two seeds."""
import sys, os, itertools, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *
SY = ("chatterbox", "f5", "qwen"); FIVE = ("clean", "pipeline", "mp3", "opus", "phone"); ARMS = dict(noroom=FIVE, six=FIVE + ("room",), mit=FIVE + ("measured",), clean=("clean",)); EP, LR, BS, MB = 4, 3e-5, 32, 8     # each batch of 32 is computed in parts of 8 to save memory; the gradient is that of the whole batch
torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; OUT = ROOT / "score_rooms"; OUT.mkdir(exist_ok=True)
class SSLNet(nn.Module):                                                                            # as in box/train.py
    def __init__(s):
        super().__init__(); from transformers import Wav2Vec2Model
        s.m = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m", layerdrop=0., mask_time_prob=0.); s.m.freeze_feature_encoder(); s.fc = nn.Linear(1024, 2)
    def forward(s, x): x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5); return s.fc(s.m(x).last_hidden_state.mean(1).float())
RUNS = [(s, None, a) for s in range(5) for a in ARMS] + [(s, h, a) for s in range(2) for h in SY for a in ARMS]
def win(n):                                                                                         # waits, because cloning and rendering may still be running
    while True:
        for d in ("trwin", "win1", "win"):
            if (ROOT / d / f"{n}.npy").exists(): return ROOT / d / f"{n}.npy"
        time.sleep(3)
def tests(held):
    if held is None: return ["replay__all__played", "replay__orig__clean"] + [f"test__{c}__{k}" for c in ("genuine",) + SY for k in ("clean", "room", "measured")] + [f"ears__genuine__{k}" for k in ("clean", "room", "measured", "speaker")]
    return [f"test__{c}__{k}" for c in ("genuine", held) for k in ("clean", "room", "measured", "speaker0", "speaker1", "speaker2")] + [f"ears__{c}__{k}" for c in ("genuine", held) for k in ("clean", "room", "measured", "speaker")]
if __name__ == "__main__":
    sh, nsh = int(sys.argv[1]), int(sys.argv[2]); keep = np.flatnonzero(np.load(ROOT / "trwin/dev_keep.npy")); W = {(c, k): np.load(ROOT / "trwin" / f"dev__{c}__{k}.npy", mmap_mode="r")[keep] for c in ("genuine",) + SY for k in FIVE + ("room", "measured")}; n = len(W["genuine", "clean"])
    for seed, held, arm in RUNS[sh::nsh]:
        f = OUT / f"{arm}__{held or 'all'}__s{seed}.npz"
        if f.exists(): continue
        if time.time() > float(os.environ.get("DEADLINE", "inf")): print("DEADLINE", f.stem, flush=True); break
        t = time.time(); cl = ["genuine"] + [c for c in SY if c != held]; torch.manual_seed(seed); m = SSLNet().cuda().train(); g = np.random.default_rng([seed, 7]); hd = {id(p) for p in m.fc.parameters()}; P = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([dict(params=[p for p in P if id(p) not in hd], lr=LR), dict(params=[p for p in P if id(p) in hd], lr=1e-3)], weight_decay=1e-4); w = torch.tensor([len(cl) - 1., 1.], device="cuda")
        N = n * len(cl); T = EP * (N // BS); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 50) * max(.02, 1 - i / T)); L = []
        for ep in range(EP):
            order, u = g.permutation(N)[: N // BS * BS].reshape(-1, BS), g.random(N)                # same draws in every arm
            for ix in order:
                x = np.stack([W[cl[i // n], ARMS[arm][int(u[i] * len(ARMS[arm]))]][i % n] for i in ix]); y = torch.from_numpy((ix // n > 0).astype(np.int64)).cuda()
                x = torch.from_numpy(x).cuda(non_blocking=True); tot = w[y].sum(); l = 0.; opt.zero_grad(set_to_none=True)
                for j in range(0, BS, MB):
                    with torch.autocast("cuda", torch.bfloat16): z = m(x[j:j + MB].float() / 32767)
                    q = F.cross_entropy(z.float(), y[j:j + MB], weight=w, reduction="sum") / tot; q.backward(); l += q.detach()
                nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sched.step(); L.append(l.item())
        m.eval(); R = {}; tt = round(time.time() - t)
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            for s in tests(held): a = np.load(win(s), mmap_mode="r"); z = torch.cat([m(torch.from_numpy(np.array(a[i:i + 16])).cuda().float() / 32767).float() for i in range(0, len(a), 16)]); R[s] = (z[:, 1] - z[:, 0]).cpu().numpy()
        np.savez(str(f)[:-4] + ".tmp.npz", loss=np.array(L), **R); os.rename(str(f)[:-4] + ".tmp.npz", f); del m, opt; torch.cuda.empty_cache()
        print("TRAINED", f.stem, "loss by epoch", [round(float(np.mean(L[i:i + N // BS])), 3) for i in range(0, len(L), N // BS)], f"train {tt} s, peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB, all {round(time.time() - t)} s", flush=True)
    print("ROOMS_DONE", sh, flush=True)
