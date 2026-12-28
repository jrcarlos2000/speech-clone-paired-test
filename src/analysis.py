"""Analysis of the controlled study.
usage: analysis.py <dev|test|vctk> [draws=10000] [--no-exclusions]     writes results/<split>[_noex].json
test and vctk need results/freeze.json, whose hashes must match the files below."""
import sys, json, csv, pathlib, hashlib, itertools, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import stats as S
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]; BOX = ROOT / "cache/box"
split = sys.argv[1]; args = [a for a in sys.argv[2:] if not a.startswith("--")]
DRAWS = int(args[0]) if args else 10000; NOEX = "--no-exclusions" in sys.argv
EVERYDAY = ["clean", "pipeline", "mp3", "opus", "phone", "room"]; EXPLORE = ["encodec", "vocos", "perth", "reverb", "noise", "measured"]
SYSTEMS = ["chatterbox", "f5", "qwen"]; CLASSES = ["genuine"] + SYSTEMS
BACKBONES = ["w2vS", "w2vL", "mms300", "mms1b", "xlsr1b", "xlsr2b"]
DETECTORS = ["aasist"] + [b + s for b in BACKBONES for s in ("-da", "-nda")]
RHO = [.5, .75, .9, .95, .99, 1.]
FREEZE = ["PROTOCOL.md", "src/analysis.py", "src/stats.py", "box/train.py", "box/render.py", "box/chains.py", "box/score.py", "box/detectors.py"]

if split != "dev":
    frozen = json.load(open(ROOT / "results/freeze.json"))["sha256"]
    for p in FREEZE: assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == frozen[p], f"changed after freeze: {p}"

# ---------------------------------------------------------------- sentences and exclusions
rows = [r for r in csv.DictReader(open(ROOT / "manifest.csv")) if r["role"] == "target"]
rows.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"]))          # the order of every score array
TG = {s: [r for r in rows if r["split"] == s] for s in ("dev", "test", "vctk")}
QC = {(q["uid"], q["cls"]): q for q in map(json.loads, open(BOX / "qc.jsonl"))}


def keep(s):
    """A sentence stays only if all three clones read it (WER within .30 of the genuine clip) at a plausible length."""
    out = []
    for r in TG[s]:
        g = QC[r["uid"], "genuine"]; c = [QC[r["uid"], k] for k in SYSTEMS]
        out.append(all(q["wer"] - g["wer"] <= .30 and .5 <= q["dur"] / g["dur"] <= 2 for q in c))
    return np.array(out) | NOEX


KEEP = {s: keep(s) for s in {"dev", split}}
SPK = {s: np.array([r["speaker"] for r in TG[s]])[KEEP[s]] for s in KEEP}
load = lambda folder, s, c, k: np.load(BOX / folder / f"{s}__{c}__{k}.npy")[KEEP[s]].astype(np.float64)
tensor = lambda d, s, chains: np.stack([[load(f"score/{d}", s, c, k) for k in chains] for c in CLASSES])   # [class, chain, sentence]
boot = S.Boot(SPK[split], DRAWS, 42); boot_dev = S.Boot(SPK["dev"], DRAWS, 43)
out = dict(split=split, draws=DRAWS, kept={s: [int(k.sum()), len(k)] for s, k in KEEP.items()}, speakers=len(boot.n), det={}, train={}, hyp={})
out["excluded_by_subset"] = {s: {u: int(sum(not k for k, r in zip(KEEP[s], TG[s]) if r["subset"] == u)) for u in sorted({r["subset"] for r in TG[s]})} for s in KEEP}
qs = [[QC[r["uid"], c] for r, k in zip(TG[split], KEEP[split]) if k] for c in CLASSES]
out["quality"] = {c: dict(wer=float(np.mean([q["wer"] for q in v])), sim=float(np.mean([q["sim"] for q in v])), sim_other=float(np.mean([q["sim_other"] for q in v])), dur=float(np.median([q["dur"] for q in v]))) for c, v in zip(CLASSES, qs)}
est = lambda d: dict(est=float(d[0]), ci=S.ci(d[1:]).tolist())                                       # row 0 = all speakers once


def weighted_q95(x, b):
    """95th percentile of dev clean genuine scores in every bootstrap draw."""
    ix = [np.flatnonzero(b.inv == s) for s in range(len(b.n))]
    return np.array([np.quantile(x[np.concatenate([np.repeat(ix[s], int(w[s])) for s in np.flatnonzero(w)])], .95) for w in b.w])


# ---------------------------------------------------------------- pretrained detectors
CVR, FA, MISS, ERR = {}, {}, {}, {}
for d in [d for d in DETECTORS if (BOX / "score" / d).exists()]:
    t = tensor(d, split, EVERYDAY); ex = [k for k in EXPLORE if all((BOX / f"score/{d}/{split}__{c}__{k}.npy").exists() for c in CLASSES)]   # exploratory chains may be missing
    nn = tensor(d, split, ex) if ex else np.zeros((4, 0, t.shape[2])); th = weighted_q95(load(f"score/{d}", "dev", "genuine", "clean"), boot_dev)
    m = boot.mean(t)                                                                                 # [draw, class, chain]
    V = (m[:, 1:] - m[:, :1]).mean((1, 2)); C = boot.chain_sd(t[0]); Cc = np.mean([boot.chain_sd(x) for x in t[1:]], 0)
    # false alarms under a threshold that is itself re-estimated from resampled development speakers
    al = np.concatenate([t, nn], 1); err = np.empty((len(th), 4, al.shape[1]))                      # share above the threshold, [draw, class, chain]
    for i in range(0, len(th), 250):
        j = slice(i, i + 250); hit = (al[None] > th[j, None, None, None]).astype(np.float32)
        err[j] = np.einsum("dkcn,dn->dkc", hit, boot.w[j][:, boot.inv].astype(np.float32), optimize=True) / (boot.w[j] @ boot.n)[:, None, None]
    fa, miss = err[:, 0, :6], 1 - err[:, 1:, :6].mean(1); ERR[d] = {k: err[:, :, i] for i, k in enumerate(EVERYDAY + ex)}
    A = np.stack([[boot.auc(t[i:i + 1, k], t[0, k]) for k in range(len(EVERYDAY))] for i in (1, 2, 3)])  # [system, chain, draw]
    allp = t[1:].transpose(1, 0, 2)
    cross = np.array([[S.auc(allp[a].ravel(), t[0, b]) for b in range(6)] for a in range(6)])       # clone on chain a, genuine on chain b
    out["det"][d] = dict(
        V=est(V), V_system=(m[0, 1:] - m[0, :1]).mean(1).tolist(), C=est(C), C_clone=est(Cc), CVR=est(C / V), CVR_system=[est(C / (m[:, i] - m[:, 0]).mean(1)) for i in (1, 2, 3)], CVR_clone=est(Cc / V), auc=A[:, :, 0].tolist(), auc_mean=est(A.mean((0, 1))),
        auc_chain=[est(A[:, k].mean(0)) for k in range(6)], fa=[est(fa[:, k]) for k in range(6)], threshold=float(th[0]),
        miss=[est(miss[:, k]) for k in range(6)], miss_system=(t[1:] <= th[0]).mean(2).tolist(),
        above_zero=(t > 0).mean(2).tolist(), eer=[S.eer(allp[k].ravel(), t[0, k]) for k in range(6)], cross=cross.tolist(),
        genuine_mean=m[0, 0].tolist(), clone_mean=m[0, 1:].tolist(), genuine_sd=t[0].std(1).tolist(),
        explore=dict(chains=ex, above_zero=(nn > 0).mean(2).tolist(), miss=(nn[1:] <= th[0]).mean((0, 2)).tolist(), miss_system=(nn[1:] <= th[0]).mean(2).tolist(), clone_mean=nn[1:].mean(2).tolist(), auc=[[S.auc(nn[i, k], nn[0, k]) for k in range(len(ex))] for i in (1, 2, 3)], fa=(nn[0] > th[0]).mean(1).tolist(), genuine_mean=nn[0].mean(1).tolist()))
    CVR[d], FA[d], MISS[d] = C / V, fa, miss
    print(f"{d:11s} V {V[0]:6.2f}  C {C[0]:5.2f}  CVR {CVR[d][0]:.2f}  AUC {A[:, :, 0].mean():.3f}  FA", " ".join(f"{x:.2f}" for x in fa[0]), " miss", " ".join(f"{x:.2f}" for x in miss[0]), flush=True)


# averages over the six backbones: share flagged per chain, for genuine speech and each cloning system
out["group"] = {}
for g in ("-da", "-nda"):
    L = [ERR[b + g] for b in BACKBONES if b + g in ERR]
    if L: out["group"][g[1:]] = dict(n=len(L), flagged={k: dict({c: est(np.mean([e[k][:, i] for e in L], 0)) for i, c in enumerate(CLASSES)}, clones=est(np.mean([e[k][:, 1:].mean(1) for e in L], 0))) for k in EVERYDAY + EXPLORE if all(k in e for e in L)})


def hypothesis(name, d, **kw): out["hyp"][name] = dict(**est(d), p=S.pval(d[1:]), **kw)


da = [b + "-da" for b in BACKBONES if b + "-da" in FA]; pairs = [b for b in BACKBONES if b + "-da" in CVR and b + "-nda" in CVR]
if da: hypothesis("H2", np.mean([FA[d][:, 1:].mean(1) - FA[d][:, 0] for d in da], 0), n_detectors=len(da))
HARD = [EVERYDAY.index(k) for k in ("mp3", "phone", "room")]
if da: hypothesis("H4", np.mean([MISS[d][:, HARD].mean(1) - MISS[d][:, 0] for d in da], 0), n_detectors=len(da))
if pairs: hypothesis("H3", np.mean([CVR[b + "-nda"] - CVR[b + "-da"] for b in pairs], 0), pairs=pairs)


# ---------------------------------------------------------------- confounded training
def record(name, res):
    """res: {rho: (A, B)} with A, B = [run, class, sentence] scores on the chain that genuine / clones mostly had in training."""
    o, sw = {}, {}
    for rho, (a, b) in res.items():
        kept = np.stack([boot.auc(y[1:], x[0]) for x, y in zip(a, b)]); swapped = np.stack([boot.auc(x[1:], y[0]) for x, y in zip(a, b)])
        same = np.stack([(boot.auc(x[1:], x[0]) + boot.auc(y[1:], y[0])) / 2 for x, y in zip(a, b)])  # both classes on one chain: no cue at test
        sw[rho] = swapped.mean(0); o[str(rho)] = dict(aligned=est(kept.mean(0)), swapped=est(sw[rho]), same=est(same.mean(0)), runs=swapped[:, 0].tolist())
    out["train"][name] = o; hypothesis("H1-" + name, sw[.5] - sw[.95])
    print(name, {r: [round(v[k]["est"], 3) for k in ("aligned", "same", "swapped")] for r, v in o.items()}, flush=True)


def features(kind, s):
    f = "feat" if kind == "signal" else "score/xlsr300-frozen"
    return np.stack([[load(f, s, c, k) for k in EVERYDAY] for c in CLASSES]).astype(np.float32)      # [class, chain, sentence, dim]


def probe(F, rho, a, b, seed):
    g = np.random.default_rng(seed); n = F.shape[2]; X, Y = [], []
    for c in range(4):
        main = np.zeros(n, bool); main[g.permutation(n)[: round(rho * n)]] = True
        X.append(F[c, np.where(main, a if c == 0 else b, b if c == 0 else a), np.arange(n)]); Y.append(np.full(n, c > 0))
    reg = .01 if F.shape[-1] > 100 else 1.
    return make_pipeline(StandardScaler(), LogisticRegression(C=reg, class_weight="balanced", max_iter=400)).fit(np.concatenate(X), np.concatenate(Y))


PERMS = list(itertools.permutations(range(6), 2))
for kind in ("signal", "xlsr-frozen"):
    if kind == "xlsr-frozen" and not (BOX / "score/xlsr300-frozen").exists(): continue
    Fd = features(kind, "dev"); Fe = Fd if split == "dev" else features(kind, split); u = np.unique(SPK["dev"])
    if split == "dev": folds = [(np.flatnonzero(~np.isin(SPK["dev"], u[f::2])), np.flatnonzero(np.isin(SPK["dev"], u[f::2]))) for f in (0, 1)]
    else: folds = [(np.arange(Fd.shape[2]), np.arange(Fe.shape[2]))]
    res = {}
    for rho in RHO:
        sa, sb = np.zeros((2, len(PERMS), 4, Fe.shape[2]))
        for j, (a, b) in enumerate(PERMS):
            for tr, te in folds:
                m = probe(Fd[:, :, tr], rho, a, b, [42, j, round(rho * 100)])
                for c in range(4): sa[j, c, te] = m.decision_function(Fe[c, a][te]); sb[j, c, te] = m.decision_function(Fe[c, b][te])
        res[rho] = (sa, sb)
    record(kind, res)
if split != "dev":
    for arch, name in (("aasist", "aasist-ft"), ("xlsr", "xlsr-ft")):
        runs = {}                                                                                    # rho -> (pair, seed) -> scores on both chains
        for f in sorted((BOX / "train" / arch).glob("*.npz")):
            pair, rho, seed = f.stem.split("__"); z = np.load(f)
            runs.setdefault(float(rho[3:]), {})[pair, seed] = [np.stack([z[f"{split}__{c}__{k}"][KEEP[split]] for c in CLASSES]).astype(np.float64) for k in pair.split("-")]
        both = sorted(set(runs.get(.5, {})) & set(runs.get(.95, {})))                                # unfinished runs: compare the same pairs and seeds only
        if both:
            record(name, {r: tuple(np.stack([runs[r][k][q] for k in both if k in runs[r]]) for q in (0, 1)) for r in sorted(runs) if set(both) & set(runs[r])})
            out["train"][name]["conditions"] = {str(r): [list(k) for k in both if k in runs[r]] for r in runs}

# ---------------------------------------------------------------- Holm over all primary hypotheses present
worst = 0
for i, (p, k) in enumerate(sorted((v["p"], k) for k, v in out["hyp"].items())):
    worst = max(worst, min(1, p * (len(out["hyp"]) - i))); out["hyp"][k]["p_holm"] = worst
json.dump(out, open(ROOT / "results" / f"{split}{'_noex' if NOEX else ''}.json", "w"), indent=1)
print(json.dumps(out["hyp"], indent=1)); print("kept", out["kept"], out["excluded_by_subset"])
