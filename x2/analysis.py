"""Analysis of the second experiment (PROTOCOL-2.md). usage: analysis.py [draws=10000]   writes <X2>/../../results/x2.json (or $OUT)
Scores: $X2/score/<detector>/{ears__<cls>__<chain>, test__<cls>__speaker<0-2>, replay__all__played, replay__orig__clean}.npy; $X2/score_rooms/<arm>__<all|held system>__s<seed>.npz; first-experiment scores from cache/box/score."""
import sys, os, json, csv, pathlib, hashlib, warnings, numpy as np; warnings.filterwarnings("ignore")
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R = pathlib.Path(__file__).resolve().parents[1]; [sys.path.insert(0, str(R / d)) for d in ("src", "x2", "box")]
import stats as S, ir as I
X2 = pathlib.Path(os.environ.get("X2", R / "cache/x2")); B1 = R / "cache/box"; DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
if "X2" not in os.environ:                                                                           # real scores: the protocol and the code must be the published ones
    for p, h in json.load(open(R / "results/freeze2.json"))["sha256"].items(): assert hashlib.sha256((R / p).read_bytes()).hexdigest() == h, f"changed after freeze: {p}"
SY = ["chatterbox", "f5", "qwen"]; CL = ["genuine"] + SY; EV = ["clean", "pipeline", "mp3", "opus", "phone", "room"]; EC = EV + ["measured", "speaker"]; DA = [b + "-da" for b in ("w2vS", "w2vL", "mms300", "mms1b", "xlsr1b", "xlsr2b")]
ALL = ["aasist"] + DA + [d.replace("-da", "-nda") for d in DA]; est = lambda v: dict(est=float(v[0]), ci=S.ci(v[1:]).tolist()); out = dict(draws=DRAWS, hyp={})

def manifest(p, split): r = [r for r in csv.DictReader(open(p)) if r["role"] == "target" and r["split"] == split]; r.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"])); return r
def keep(T, qc):
    Q = {(q["uid"], q["cls"]): q for q in map(json.loads, open(qc))}; ok = lambda r: all(Q[r["uid"], c]["wer"] - Q[r["uid"], "genuine"]["wer"] <= .3 and .5 <= Q[r["uid"], c]["dur"] / Q[r["uid"], "genuine"]["dur"] <= 2 for c in SY)
    return np.array([ok(r) for r in T]), Q
T = {"dev": manifest(R / "manifest.csv", "dev"), "test": manifest(R / "manifest.csv", "test"), "ears": manifest(X2 / "root/manifest.csv", "ears")}; K = {}
for s in T: K[s], Q = keep(T[s], B1 / "qc.jsonl" if s != "ears" else X2 / "qc.jsonl")
SP = {s: np.array([r["speaker"] for r in T[s]])[K[s]] for s in T}; b = {s: S.Boot(SP[s], DRAWS, 43 if s == "dev" else 42) for s in T}; memo = {}
out["kept"] = {s: [int(K[s].sum()), len(K[s]), len(b[s].n)] for s in T}; style = np.array([r["subset"] for r in T["ears"]])[K["ears"]]
out["quality"] = {c: {k: float(np.mean([Q[r["uid"], c][k] for r, o in zip(T["ears"], K["ears"]) if o])) for k in ("wer", "sim", "sim_other", "dur")} for c in CL}; out["ears_kept_by_style"] = {s: [int((style == s).sum()), sum(r["subset"] == s for r in T["ears"])] for s in ("unscripted", "read")}

def load(d, s, c, k):
    if (d, s, c, k) not in memo:
        f = (X2 if s == "ears" or k.startswith("speaker") or s == "replay" else B1) / "score" / d / f"{s}__{c}__{k}.npy"; x = np.load(f); memo[d, s, c, k] = (x[ONE] if k == "played" else x if s == "replay" else x[K[s]]).astype(np.float64 if x.ndim == 1 else np.float32)
    return memo[d, s, c, k]
def rate(hit_x, th, B, sub=None, below=False):
    """Weighted share of clips above (or not above) the threshold in every draw. th: one value per draw."""
    m = np.ones(len(hit_x), bool) if sub is None else sub; x = hit_x[m]; W = B.w[:, B.inv[m]]; v = np.empty(len(th))
    for i in range(0, len(th), 1000): j = slice(i, i + 1000); v[j] = ((x[None] > th[j, None]) * W[j]).sum(1) / np.maximum(W[j].sum(1), 1e-9)
    return 1 - v if below else v
def level(x, B, sub=None, fa=.05):
    """Lowest threshold with at most a share fa of x above it, in every draw."""
    m = np.ones(len(x), bool) if sub is None else sub; x = x[m]; o = np.argsort(x); c = np.cumsum(B.w[:, B.inv[m]][:, o], 1); return x[o][np.argmax(c >= (1 - fa) * c[:, -1:] - 1e-9, 1)]
def fixed(x):                                                                                        # exactly as in src/analysis.py
    B = b["dev"]; ix = [np.flatnonzero(B.inv == s) for s in range(len(B.n))]; return np.array([np.quantile(x[np.concatenate([np.repeat(ix[s], int(w[s])) for s in np.flatnonzero(w)])], .95) for w in B.w])
def hyp(k, d): out["hyp"][k] = dict(**est(d), p=S.pval(d[1:]))
# the pipeline must reproduce the first experiment: its development clips were rendered and scored again
out["check"] = {}
for d in ALL:
    x, y = np.load(X2 / f"score/{d}/check__genuine__clean.npy").astype(float), np.load(B1 / f"score/{d}/dev__genuine__clean.npy").astype(float); out["check"][d] = [float(np.corrcoef(x, y)[0, 1]), float((x - y).mean() / y.std()), float(np.abs(x - y).max())]
    assert out["check"][d][0] > .995 and abs(out["check"][d][1]) < .02, ("scores of the first experiment not reproduced", d, out["check"][d])
mean6 = lambda M: np.mean([M[d] for d in DA], 0)
TH = {d: fixed(load(d, "dev", "genuine", "clean")) for d in ALL}

# ---- EARS: speech the public detectors were not trained on
E = b["ears"]; half = np.isin(SP["ears"], np.unique(SP["ears"])[::2]); out["ears"] = {}; FA, MF, ML, MS = {}, {}, {}, {}; out["ears_det"] = {}
for d in ALL:
    g = load(d, "ears", "genuine", "clean"); loc = [level(g, E, ~half), level(g, E, half)]               # a threshold from one half of the speakers is used on the other half
    t = np.stack([[load(d, "ears", c, k) for k in EC] for c in CL])
    share = [np.array([(E.w[:, E.inv[h]]).sum(1)]) for h in (half, ~half)]; tot = share[0] + share[1]
    def local(x, below): return ((rate(x, loc[0], E, half, below) * share[0] + rate(x, loc[1], E, ~half, below) * share[1]) / tot)[0]
    FA[d] = np.stack([rate(t[0, k], TH[d], E) for k in range(8)]); MF[d] = np.stack([[rate(t[c, k], TH[d], E, None, True) for k in range(8)] for c in (1, 2, 3)]); ML[d] = np.stack([[local(t[c, k], True) for k in range(8)] for c in (1, 2, 3)]); MS[d] = np.stack([local(t[0, k], False) for k in range(8)])
    m = E.mean(t[:, :6]); V = (m[:, 1:] - m[:, :1]).mean((1, 2)); C = E.chain_sd(t[0, :6]); Cc = np.mean([E.chain_sd(x) for x in t[1:, :6]], 0); A = np.stack([[E.auc(t[c:c + 1, k], t[0, k]) for k in range(8)] for c in (1, 2, 3)])
    ref = load(d, "test", "genuine", "clean"); out["ears_det"][d] = dict(V=est(V), C=est(C), CVR=est(C / V), CVR_clone=est(Cc / V), auc=[est(A[:, k].mean(0)) for k in range(8)], zero=(t > 0).mean(2).tolist(), corpus_shift=float((g.mean() - ref.mean()) / V[0]), genuine_mean=float(g.mean()),
        fa=[est(x) for x in FA[d]], miss=[est(x) for x in MF[d].mean(0)], miss_local=[est(x) for x in ML[d].mean(0)], fa_local=[est(x) for x in MS[d]], style={s: dict(fa=est(rate(t[0, 0], TH[d], E, style == s)), miss=est(np.mean([rate(t[c, 0], TH[d], E, style == s, True) for c in (1, 2, 3)], 0)), miss_room=est(np.mean([rate(t[c, 5], TH[d], E, style == s, True) for c in (1, 2, 3)], 0)), **{f"miss_matched_{k}": est(np.mean([rate(t[c, i], level(t[0, i], E, style == s), E, style == s, True) for c in (1, 2, 3)], 0)) for k, i in (("clean", 0), ("room", 5))}) for s in ("unscripted", "read")})
fa, mf, ml, ms = map(mean6, (FA, MF, ML, MS)); ix = {k: i for i, k in enumerate(EC)}
for k, i in ix.items(): out["ears"][k] = dict(fa=est(fa[i]), miss=est(mf[:, i].mean(0)), miss_local=est(ml[:, i].mean(0)), fa_local=est(ms[i]), **{f"miss_local_{c}": est(ml[j, i]) for j, c in enumerate(SY)}, **{f"miss_{c}": est(mf[j, i]) for j, c in enumerate(SY)})
hyp("X1", (ml[:, ix["room"]] - ml[:, ix["clean"]]).mean(0)); hyp("X2", (ml[:, ix["speaker"]] - ml[:, ix["clean"]]).mean(0))

# ---- LibriSpeech test sentences through measured loudspeaker-room-microphone setups
P = b["test"]; IRS = I.load(X2 / "root/ir"); names = sorted(IRS); pos = np.flatnonzero(K["test"]); drawn = np.array([[names.index(I.assign(IRS, i, j, 3)) for j in range(3)] for i in pos]); D = np.array([I.drr(IRS[n]) for n in names]); out["setups"] = dict(usable=len(names), drr=np.percentile(D, [5, 25, 50, 75, 95]).round(1).tolist())
G = {c: {} for c in CL}; dose = {c: {} for c in ("genuine", "clones")}; edges = np.quantile(D[drawn], [0, 1 / 3, 2 / 3, 1]); edges[-1] += 1
for d in ALL:
    for c in CL:
        z = np.stack([load(d, "test", c, f"speaker{j}") for j in range(3)]); f = np.mean([rate(q, TH[d], P) for q in z], 0); G[c][d] = np.stack([rate(load(d, "test", c, "clean"), TH[d], P), f])
        hit = (z > TH[d][0]).T; dose["genuine" if c == "genuine" else "clones"].setdefault(d, []).append([hit[(D[drawn] >= lo) & (D[drawn] < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])
out["test"] = {c: dict(clean=est(mean6(G[c])[0]), speaker=est(mean6(G[c])[1])) for c in CL}; cl = np.mean([mean6(G[c]) for c in SY], 0); out["test"]["clones"] = dict(clean=est(cl[0]), speaker=est(cl[1])); hyp("X3", cl[0] - cl[1])
# sensitivity: setups resampled as well as speakers (X2 and X3 above treat the usable setups as given)
g2 = np.random.default_rng(44); WS = np.vstack([np.ones(len(names)), np.stack([np.bincount(g2.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(DRAWS)])])
def rate2(x, th, B, setup, m=None): m = np.ones(len(x), bool) if m is None else m; x = x[m]; W = B.w[:, B.inv[m]] * WS[:, setup[m]]; return np.concatenate([((x[None] <= th[i:i + 1000, None]) * W[i:i + 1000]).sum(1) for i in range(0, len(th), 1000)]), W.sum(1)
a3 = np.mean([np.mean([np.divide(*rate2(load(d, "test", c, f"speaker{j}"), TH[d], P, drawn[:, j])) for c in SY for j in range(3)], 0) for d in DA], 0); epos = np.flatnonzero(K["ears"]); es = np.array([names.index(I.assign(IRS, i)) for i in epos]); a2 = []
for d in DA:
    gc = load(d, "ears", "genuine", "clean"); L = [level(gc, E, ~half), level(gc, E, half)]
    for c in SY: x = load(d, "ears", c, "speaker"); n1, w1 = rate2(x, L[0], E, es, half); n2, w2 = rate2(x, L[1], E, es, ~half); a2.append((n1 + n2) / (w1 + w2))
out["setup_sensitivity"] = dict(X2=est(np.mean(a2, 0) - ml[:, ix["clean"]].mean(0)), X3=est(a3 - (1 - cl[0])))
q_ = {k: np.mean([np.mean(v[d], 0) for d in DA], 0) for k, v in dose.items()}; out["dose"] = dict(edges=edges.tolist(), genuine_false_alarms=q_["genuine"].tolist(), clones_missed=(1 - q_["clones"]).tolist()); out["test_det"] = {d: {c: [float(x[0]) for x in G[c][d]] for c in CL} for d in ALL}

# ---- ReplayDF: clips really played through a loudspeaker and recorded
rows = json.load(open(X2 / "replay/rows.json")); OJ = json.load(open(X2 / "replay/orig_names.json")); on = {n: i for i, n in enumerate(OJ["names"])}; first = {}; [first.setdefault(r["recorded_file"], i) for i, r in enumerate(rows)]
ONE = np.array(sorted(first.values())); rows = [rows[i] for i in ONE]                                # one setup is listed twice in the published metadata
uid = np.array([r["uid"] for r in rows]); fake = np.array([r["label"] == "spoof" for r in rows]); arch = np.array([r["architecture"] for r in rows])
have = ~fake & np.array([r["original_file"] in on for r in rows]); og = np.array([on.get(r["original_file"], -1) for r in rows]); U = S.Boot(uid, DRAWS, 42); RA, RO, RM, RL, RE = {}, {}, {}, {}, {}; out["replay_det"] = {}
def pick(m): q = object.__new__(S.Boot); q.names, q.w, q.inv = U.names, U.w, U.inv[m]; q.n = np.bincount(q.inv, minlength=len(U.names)).astype(float); return q
Bg, Bf, Bh = pick(~fake), pick(fake), pick(have)
def auc2(pos, neg):
    """AUC per draw for different clips of the same setups."""
    k = len(U.names); o = np.argsort(neg, kind="stable"); sn = neg[o]; c = np.vstack([np.zeros(k), np.cumsum(np.eye(k)[Bg.inv[o]], 0)]); below = (c[np.searchsorted(sn, pos, "left")] + c[np.searchsorted(sn, pos, "right")]) / 2
    M = np.zeros((k, k)); np.add.at(M, Bf.inv, below); return np.einsum("ds,st,dt->d", U.w, M, U.w, optimize=True) / ((U.w @ Bf.n) * (U.w @ Bg.n))
for d in ALL:
    x = load(d, "replay", "all", "played"); o = load(d, "replay", "orig", "clean")[og[have]]; lo = level(o, Bh)
    RA[d], RO[d], RM[d] = rate(x[have], TH[d], Bh), rate(o, TH[d], Bh), rate(x[fake], TH[d], Bf, None, True); RL[d] = rate(x[fake], lo, Bf, None, True); RE[d] = np.stack([rate(x[fake], level(x[~fake], Bg, None, f), Bf, None, True) for f in (.05, .1, .2)]); a = auc2(x[fake], x[~fake])
    out["replay_det"][d] = dict(fa_played=est(RA[d]), fa_original=est(RO[d]), miss=est(RM[d]), miss_at_original=est(RL[d]), miss_matched=est(RE[d][0]), auc=est(a), eer=S.eer(x[fake], x[~fake]), zero=[float((o > 0).mean()), float((x[~fake] > 0).mean()), float((x[fake] > 0).mean())], miss_arch={k: float((x[fake & (arch == k)] <= TH[d][0]).mean()) for k in sorted(set(arch[fake]))})
out["replay"] = dict(clips=[int((~fake).sum()), int(fake.sum())], paired=int(have.sum()), originals=len(on), setups=len(U.names), fa_played=est(mean6(RA)), fa_original=est(mean6(RO)), miss=est(mean6(RM)), miss_at_original=est(mean6(RL)), miss_matched={str(f): est(mean6(RE)[i]) for i, f in enumerate((.05, .1, .2))}, auc_mean=float(np.mean([out["replay_det"][d]["auc"]["est"] for d in DA])), eer_mean=float(np.mean([out["replay_det"][d]["eer"] for d in DA])))
hyp("X4", mean6(RA) - mean6(RO)); reader = np.array([r["original_file"].split("/")[3] if not r["label"] == "spoof" else "" for r in rows]); near = np.zeros(len(rows), bool)
near[have] = np.abs(np.array([r["dur"] for r in rows])[have] - np.array(OJ["dur"])[og[have]]) <= .5     # same length after trimming, so both windows show the same part of the sentence
def change(m): B = pick(m); return np.mean([rate(load(d, "replay", "all", "played")[m], TH[d], B) - rate(load(d, "replay", "orig", "clean")[og[m]], TH[d], B) for d in DA], 0)
out["replay"]["change_by_reader"] = {n: est(change(have & (reader == n))) for n in sorted(set(reader) - {""})}; out["replay"]["change_same_length"] = dict(n=int(near.sum()), **est(change(near)))

# ---- does the impulse response of a setup predict what happens to clips really recorded there?
common = [n for n in names if n in set(uid)]; ci = np.array([names.index(n) for n in common]); g = np.random.default_rng(42); pickd = np.vstack([np.arange(len(common)), g.integers(0, len(common), (DRAWS, len(common)))]); out["agreement"] = {}
def spear(a, c): x, y = rankdata(a, axis=1), rankdata(c, axis=1); x -= x.mean(1, keepdims=True); y -= y.mean(1, keepdims=True); return (x * y).sum(1) / np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))
def by_setup(d, cs): M = np.mean([[load(d, "test", c, f"speaker{j}") - load(d, "test", c, "clean") for j in range(3)] for c in cs], 0).T; return np.array([M[drawn == i].mean() for i in ci])
for lab, m, cs in (("clones", fake, SY), ("genuine", ~fake, ["genuine"])):
    r = np.mean([spear(np.array([load(d, "replay", "all", "played")[m & (uid == n)].mean() for n in common])[pickd], by_setup(d, cs)[pickd]) for d in DA], 0); out["agreement"][lab] = est(r); hyp("X5", r) if lab == "clones" else None
ch = {d: load(d, "replay", "all", "played") - np.where(have, load(d, "replay", "orig", "clean")[og], np.nan) for d in DA}; r_ = np.mean([spear(np.array([ch[d][have & (uid == n)].mean() for n in common])[pickd], by_setup(d, ["genuine"])[pickd]) for d in DA], 0); out["agreement"]["genuine_change"] = est(r_)     # played minus original of the same clip
dr = D[ci]; out["agreement"]["drr_only"] = {lab: est(np.mean([spear(np.array([load(d, "replay", "all", "played")[m & (uid == n)].mean() for n in common])[pickd], dr[pickd]) for d in DA], 0)) for lab, m in (("clones", fake), ("genuine", ~fake))}     # is the full response better than its direct-to-reverberant ratio?
out["agreement"]["n"] = len(common)
def halves(split):
    """Spearman-Brown reliability of per-setup means: correlation between two random halves of each setup's clips, 200 splits."""
    r = np.mean([spear(*[q[None] for q in split()])[0] for _ in range(200)]); return 2 * r / (1 + r)
def split_real(d):
    x = load(d, "replay", "all", "played"); I_ = [np.flatnonzero(fake & (uid == n)) for n in common]
    def f(): P_ = [g.permutation(q) for q in I_]; return np.array([x[q[::2]].mean() for q in P_]), np.array([x[q[1::2]].mean() for q in P_])
    return f
def split_sim(d):
    M = np.mean([[load(d, "test", c, f"speaker{j}") - load(d, "test", c, "clean") for j in range(3)] for c in SY], 0).T; V_ = [M[drawn == i] for i in ci]
    def f(): P_ = [g.permutation(q) for q in V_]; return np.array([q[::2].mean() for q in P_]), np.array([q[1::2].mean() for q in P_])
    return f
rel = np.array([[halves(split_real(d)), halves(split_sim(d))] for d in DA]); out["agreement"]["reliability"] = dict(real=float(rel[:, 0].mean()), convolved=float(rel[:, 1].mean()), ceiling=float(np.sqrt(np.clip(rel.prod(1), 0, 1)).mean()))

# ---- the probe: does training on simulated rooms help on real recordings?
F = lambda s, c, k: load("xlsr300-frozen", s, c, k); fit = lambda X, Y: make_pipeline(StandardScaler(), LogisticRegression(C=.01, class_weight="balanced", max_iter=400)).fit(X, Y); PR = {}; out["probe"] = {}; EA = {}; TS = {}; nd = K["dev"].sum()
RF = load("xlsr300-frozen", "replay", "all", "played")
for n, ch in (("clean", ["clean"]), ("no room", EV[:5]), ("six", EV), ("mit", EV[:5] + ["measured"])):
    for held in SY + [None]:
        sy = ["genuine"] + [c for c in SY if c != held]; m = fit(np.concatenate([F("dev", c, k) for k in ch for c in sy]), np.concatenate([np.full(nd, c != "genuine") for k in ch for c in sy]))
        if held is None: x = m.decision_function(RF); PR[n] = np.stack([rate(x[fake], level(x[~fake], Bg, None, f), Bf, None, True) for f in (.05, .1, .2)]); PA = auc2(x[fake], x[~fake]); continue
        for k in ("clean", "room", "measured", "speaker"): EA.setdefault((n, k), []).append(rate(m.decision_function(F("ears", held, k)), level(m.decision_function(F("ears", "genuine", k)), E), E, None, True))
        TS.setdefault(n, []).append(np.mean([rate(m.decision_function(F("test", held, f"speaker{j}")), level(m.decision_function(F("test", "genuine", f"speaker{j}")), P), P, None, True) for j in range(3)], 0))
    out["probe"][n] = dict(auc=est(PA), replay={str(f): est(PR[n][i]) for i, f in enumerate((.05, .1, .2))}, ears={k: est(np.mean(EA[n, k], 0)) for k in ("clean", "room", "measured", "speaker")}, test_speaker=est(np.mean(TS[n], 0)))
out["probe"]["room_gain"] = dict(replay={str(f): est(PR["no room"][i] - PR["six"][i]) for i, f in enumerate((.05, .1, .2))}, ears={k: est(np.mean(EA["no room", k], 0) - np.mean(EA["six", k], 0)) for k in ("clean", "room", "measured", "speaker")}, test_speaker=est(np.mean(TS["no room"], 0) - np.mean(TS["six"], 0)))
out["probe"]["gain"] = dict(replay={str(f): est(PR["clean"][i] - PR["six"][i]) for i, f in enumerate((.05, .1, .2))}, ears={k: est(np.mean(EA["clean", k], 0) - np.mean(EA["six", k], 0)) for k in ("clean", "room", "measured", "speaker")}, test_speaker=est(np.mean(TS["clean"], 0) - np.mean(TS["six"], 0))); hyp("X6", PR["no room"][0] - PR["six"][0])

# ---- real networks trained with and without rooms (x2/train_rooms.py)
RD = X2 / "score_rooms"; ARM = ("noroom", "six", "mit", "clean"); done = lambda h, q: all((RD / f"{a}__{h}__s{q}.npz").exists() for a in ARM); SD = [q for q in range(5) if done("all", q)]; HB = [(h, q) for q in range(2) if all(done(h, q) for h in SY) for h in SY]; assert len(SD) >= 3
g3 = np.random.default_rng(45); ws = np.vstack([np.ones(len(SD)), np.stack([np.bincount(g3.integers(0, len(SD), len(SD)), minlength=len(SD)) for _ in range(DRAWS)])]) / len(SD); avg = lambda M: (np.stack(M) * ws.T).sum(0)      # training seeds are resampled as well
N7 = {a: [] for a in ARM}; T7 = {a: {} for a in ARM}; H7 = {a: {} for a in ARM}; out["net"] = dict(seeds=SD, hold_blocks=[list(q) for q in HB]); hk = ("clean", "room", "measured", "speaker")
for a in ARM:
    for q in SD:
        Z = {k: v.astype(float) for k, v in np.load(RD / f"{a}__all__s{q}.npz").items()}; x = Z["replay__all__played"][ONE]; o = Z["replay__orig__clean"][og[have]]; th = level(Z["test__genuine__clean"][K["test"]], P); put = lambda k, v: T7[a].setdefault(k, []).append(v)
        N7[a].append(np.stack([rate(x[fake], level(x[~fake], Bg, None, f), Bf, None, True) for f in (.05, .1, .2)])); put("auc", auc2(x[fake], x[~fake])); [put(f"miss_{k}", rate(x[fake & (arch == k)], level(x[~fake], Bg), pick(fake & (arch == k)), None, True)) for k in sorted(set(arch[fake]))]; put("fa_played", rate(x[have], th, Bh)); put("fa_original", rate(o, th, Bh)); put("miss", rate(x[fake], th, Bf, None, True)); put("miss_at_original", rate(x[fake], level(o, Bh), Bf, None, True))
        [put(f"test_{k}_matched", np.mean([rate(Z[f"test__{c}__{k}"][K["test"]], level(Z[f"test__genuine__{k}"][K["test"]], P), P, None, True) for c in SY], 0)) for k in ("clean", "room", "measured")]; [put(f"fa_ears_{k}", rate(Z[f"ears__genuine__{k}"][K["ears"]], th, E)) for k in hk]
    for h, q in HB:
        Z = {k: v.astype(float) for k, v in np.load(RD / f"{a}__{h}__s{q}.npz").items()}
        for k in hk: H7[a].setdefault(f"ears_{k}", []).append(rate(Z[f"ears__{h}__{k}"][K["ears"]], level(Z[f"ears__genuine__{k}"][K["ears"]], E), E, None, True))
        [H7[a].setdefault(f"test_{k}", []).append(rate(Z[f"test__{h}__{k}"][K["test"]], level(Z[f"test__genuine__{k}"][K["test"]], P), P, None, True)) for k in ("clean", "room", "measured")]; H7[a].setdefault("test_speaker", []).append(np.mean([rate(Z[f"test__{h}__speaker{j}"][K["test"]], level(Z[f"test__genuine__speaker{j}"][K["test"]], P), P, None, True) for j in range(3)], 0))
    out["net"][a] = dict(replay={str(f): est(avg([v[i] for v in N7[a]])) for i, f in enumerate((.05, .1, .2))}, by_seed=[float(v[0][0]) for v in N7[a]], **{k: est(avg(v)) for k, v in T7[a].items()}, hold={k: est(np.mean(v, 0)) for k, v in H7[a].items()})
gap = lambda a, z: dict(replay={str(f): est(avg([u[i] - v[i] for u, v in zip(N7[a], N7[z])])) for i, f in enumerate((.05, .1, .2))}, by_seed=[float(u[0][0] - v[0][0]) for u, v in zip(N7[a], N7[z])], auc=est(avg([u - v for u, v in zip(T7[a]["auc"], T7[z]["auc"])])), hold={k: est(np.mean(H7[a][k], 0) - np.mean(H7[z][k], 0)) for k in H7[a]})
out["net"]["diff"] = {f"{a} minus {z}": gap(a, z) for a, z in (("noroom", "six"), ("noroom", "mit"), ("six", "mit"), ("clean", "six"), ("clean", "noroom"))}; hyp("X7", avg([u[0] - v[0] for u, v in zip(N7["noroom"], N7["six"])]))
out["matched"] = {k: est(np.mean([np.mean([rate(load(d, "ears", c, k), level(load(d, "ears", "genuine", k), E), E, None, True) for c in SY], 0) for d in DA], 0)) for k in ("clean", "room", "measured", "speaker")}

w = 0
for i, (p, k) in enumerate(sorted((v["p"], k) for k, v in out["hyp"].items())): w = max(w, min(1, p * (len(out["hyp"]) - i))); out["hyp"][k]["p_holm"] = w
json.dump(out, open(os.environ.get("OUT", R / "results/x2.json"), "w"), indent=1); q = lambda e: f"{100 * e['est']:.0f} [{100 * e['ci'][0]:.0f},{100 * e['ci'][1]:.0f}]"
print("kept", out["kept"], out["ears_kept_by_style"]); [print(k.ljust(9), "FA", q(v["fa"]), "miss", q(v["miss"]), "| local threshold: FA", q(v["fa_local"]), "miss", q(v["miss_local"])) for k, v in out["ears"].items()]
print("test", {c: (q(v["clean"]), q(v["speaker"])) for c, v in out["test"].items()}); print("replay", {k: q(v) for k, v in out["replay"].items() if isinstance(v, dict) and "est" in v}, out["replay"]["miss_matched"]["0.05"]["est"], out["replay"]["auc_mean"]); print("probe, clean minus six", {k: q(v) for k, v in out["probe"]["gain"]["replay"].items()}, "no room minus six", {k: q(v) for k, v in out["probe"]["room_gain"]["replay"].items()}); print("setups resampled too", {k: q(v) for k, v in out["setup_sensitivity"].items()}, "| by reader", {k: q(v) for k, v in out["replay"]["change_by_reader"].items()}, "| same length", out["replay"]["change_same_length"])
[print("net", a.ljust(7), "misses at 5% FA on ReplayDF", q(out["net"][a]["replay"]["0.05"]), "AUC", q(out["net"][a]["auc"]), "| fixed: FA played", q(out["net"][a]["fa_played"]), "original", q(out["net"][a]["fa_original"]), "miss", q(out["net"][a]["miss"]), "| held-out system", {k: q(v) for k, v in out["net"][a]["hold"].items()}) for a in ARM]; print("net seeds", SD, "hold", HB, {k: q(v["replay"]["0.05"]) for k, v in out["net"]["diff"].items()})
print(json.dumps(out["hyp"], indent=1)); print("agreement", out["agreement"], "dose", out["dose"])
