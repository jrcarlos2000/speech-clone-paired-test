"""Paper figures. usage: figures.py <results.json> <outdir>"""
import sys, json, pathlib, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R = json.load(open(sys.argv[1])); O = pathlib.Path(sys.argv[2]); O.mkdir(exist_ok=True, parents=True)
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"; BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SEQ = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.linewidth": .6, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": .5, "ytick.major.width": .5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
NAME = {"aasist": "AASIST", "w2vS": "wav2vec2-small", "w2vL": "wav2vec2-large", "mms300": "MMS-300M", "mms1b": "MMS-1B", "xlsr1b": "XLS-R-1B", "xlsr2b": "XLS-R-2B"}
BB = [b for b in NAME if b != "aasist"]; CH = EV = ["clean", "pipeline", "mp3", "opus", "phone", "room"]
def nm(d): return NAME[d] if d == "aasist" else NAME[d.split("-")[0]]
def save(f, n): f.savefig(O / f"{n}.pdf", bbox_inches="tight", pad_inches=.02); f.savefig(O / f"{n}.png", dpi=170, bbox_inches="tight", pad_inches=.02); plt.close(f)
D = R["det"]

def heat(a, M, cols, rows, fs=7.6):
    a.imshow(np.sqrt(M / 100), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): v = M[i, j]; a.text(j, i, f"{v:.0f}" if v >= 9.95 or v == 0 else f"{v:.1f}", ha="center", va="center", color="white" if v > 32 else INK, fontsize=fs)
    a.set_xticks(range(len(cols)), cols, fontsize=fs + .2); a.xaxis.tick_top(); a.set_yticks(range(len(rows)), rows); a.tick_params(length=0, labelcolor=INK, pad=2)
    a.set_xticks(np.arange(-.5, len(cols)), minor=True); a.set_yticks(np.arange(-.5, len(rows)), minor=True); a.grid(which="minor", color="white", lw=1.4); a.tick_params(which="minor", length=0)
    for q in a.spines.values(): q.set_visible(False)
    for y in (.5, 6.5): a.axhline(y, color="white", lw=4.5)
def sides(a, x):
    for y, t in ((3.5, "with\naugmentation"), (9.5, "without\naugmentation")): a.text(x, y, t, va="center", ha="center", fontsize=7.8, color=MUTED, rotation=90)

# --- 1. errors at a threshold fixed on clean development speech
rows = [d for d in ["aasist"] + [b + s for s in ("-da", "-nda") for b in BB] if d in D]
f, ax = plt.subplots(1, 2, figsize=(6.7, .235 * len(rows) + .5), sharey=True)
for a, k, t in zip(ax, ("fa", "miss"), ("genuine speech flagged as synthetic (%)", "clones accepted as genuine (%)")):
    heat(a, np.array([[x["est"] for x in D[d][k]] for d in rows]) * 100, CH[:6], [nm(d) for d in rows]); a.set_title(t, fontsize=8.6, pad=5, color=INK)
sides(ax[1], 6.0); f.subplots_adjust(wspace=.05); save(f, "errors")

# --- 1b. share flagged at the model's own zero threshold: older fakes against current clones, clean chain
itw = pathlib.Path(sys.argv[1]).parent / "itw.json"
if itw.exists():
    I = json.load(open(itw)); rr = [d for d in rows if d in I]; M = np.array([[I[d]["zero"][0], D[d]["above_zero"][0][0], I[d]["zero"][1]] + [D[d]["above_zero"][c][0] for c in (1, 2, 3)] for d in rr]) * 100
    f, a = plt.subplots(figsize=(4.6, .235 * len(rr) + .5)); heat(a, M, ["In-the-Wild\ngenuine", "ours\ngenuine", "In-the-Wild\nfakes", "Chatterbox", "F5-TTS", "Qwen3-TTS"], [nm(d) for d in rr]); a.axvline(1.5, color="white", lw=4.5)
    if len(rr) == 13: sides(a, 6.0)
    save(f, "era")

# --- 2. chain-to-voice ratio, with and without augmentation
f, a = plt.subplots(figsize=(3.3, 2.35)); y = 0; yt = []
for b in BB[::-1]:
    if b + "-da" not in D: continue
    p = {s: D[b + s]["CVR"] for s in ("-da", "-nda")}; a.plot([p["-da"]["est"], p["-nda"]["est"]], [y, y], color="#c9c9c9", lw=1.2, zorder=1)
    for s, c, m, o in (("-nda", ORANGE, "s", .13), ("-da", BLUE, "o", -.13)):
        a.plot(p[s]["ci"], [y + o] * 2, color=c, lw=1.6, solid_capstyle="butt", zorder=2); a.plot(p[s]["est"], y + o, m, color=c, ms=5.5, mec="white", mew=.8, zorder=3, label={"-da": "with augmentation", "-nda": "without"}[s] if y == 0 else None)
    yt.append(NAME[b]); y += 1
a.set_yticks(range(y), yt); a.tick_params(axis="y", length=0, labelcolor=INK); a.set_xlabel("chain-to-voice ratio  $C/V$"); a.set_xlim(0, None); a.grid(axis="x", color=GRID, lw=.5); a.set_axisbelow(True); a.spines["left"].set_visible(False)
h, l = a.get_legend_handles_labels(); a.legend(h[::-1], l[::-1], loc="lower center", bbox_to_anchor=(.42, 1.0), ncol=2, frameon=False, handletextpad=.3, columnspacing=1.2); save(f, "cvr")

# --- 3. confounded training
T = R["train"]; K = [k for k in ("signal", "xlsr-frozen", "aasist-ft", "xlsr-ft") if k in T]; TT = {"signal": "Signal features + LR", "xlsr-frozen": "Frozen XLS-R + LR", "aasist-ft": "AASIST, fine-tuned", "xlsr-ft": "XLS-R, fine-tuned"}
f, ax = plt.subplots(1, len(K), figsize=(6.6, 2.05), sharey=True); GX = [.5, .75, .9, .95, .99, 1.]
for a, k in zip(np.atleast_1d(ax), K):
    rh = [r for r in GX if str(r) in T[k]]; x = [GX.index(r) for r in rh]; a.axhline(.5, color=MUTED, lw=.6, ls=(0, (3, 3)))
    for s, c, m, lab in (("aligned", BLUE, "o", "same pairing as training"), ("same", AQUA, "^", "both on one chain"), ("swapped", ORANGE, "s", "pairing reversed")):
        v = [T[k][str(r)][s] for r in rh]; a.fill_between(x, [q["ci"][0] for q in v], [q["ci"][1] for q in v], color=c, alpha=.18, lw=0); a.plot(x, [q["est"] for q in v], "-", color=c, lw=1.5, marker=m, ms=4.5, mec="white", mew=.7, label=lab, zorder=3)
    a.set_xticks(range(6), ["50", "75", "90", "95", "99", "100"]); a.set_title(TT[k], fontsize=8.5, color=INK); a.set_ylim(-.02, 1.03); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True); a.set_xlim(-.3, 5.3)
np.atleast_1d(ax)[0].set_ylabel("test AUC"); f.supxlabel("training clips whose chain matches their label (%)", fontsize=8.5, y=-.1, color=INK)
h, l = np.atleast_1d(ax)[0].get_legend_handles_labels(); f.legend(h, l, loc="upper center", bbox_to_anchor=(.5, 1.12), ncol=3, frameon=False, handletextpad=.4); f.subplots_adjust(wspace=.08); save(f, "confounded")

# --- 4. what gets flagged: real voices through machines, cloned voices through rooms
KG = [("clean", "clean"), ("opus", "Opus"), ("room", "room chain"), ("encodec", "EnCodec codec"), ("perth", "Perth watermark"), ("vocos", "Vocos vocoder")]
KC = [("clean", "clean"), ("phone", "phone"), ("noise", "noise only"), ("reverb", "reverberation only"), ("measured", "measured room"), ("room", "room chain")]
def share(d, cls, k):
    x = D[d]
    if k in EV: v = x["fa"][EV.index(k)]["est"] if cls == "g" else 1 - x["miss"][EV.index(k)]["est"]
    elif k in x["explore"]["chains"]: q = x["explore"]["chains"].index(k); v = x["explore"]["fa"][q] if cls == "g" else 1 - x["explore"]["miss"][q]
    else: return None
    return 100 * v
f, ax = plt.subplots(1, 2, figsize=(6.7, 2.1), sharex=True)
for a, cls, K4, t in ((ax[0], "g", KG, "genuine speech"), (ax[1], "c", KC, "cloned speech, three systems")):
    for i, (k, lab) in enumerate(K4):
        y = len(K4) - 1 - i; a.axhline(y, color=GRID, lw=.6, zorder=0)
        for sfx, c, m, o, L in (("-nda", ORANGE, "s", -.15, "without augmentation"), ("-da", BLUE, "o", .15, "with augmentation")):
            v = [q for q in (share(b + sfx, cls, k) for b in BB if b + sfx in D) if q is not None]; a.plot(v, [y + o] * len(v), m, color=c, ms=4.6, mec="white", mew=.6, alpha=.9, clip_on=False, label=L if i == 0 else None, zorder=3)
    a.set_yticks(range(len(K4)), [l for _, l in K4[::-1]]); a.tick_params(axis="y", length=0, labelcolor=INK); a.set_xlim(0, 100); a.set_ylim(-.5, len(K4) - .5); a.set_title(t, fontsize=8.8, color=INK); a.spines["left"].set_visible(False)
f.supxlabel("flagged as synthetic at the fixed threshold (%), one mark per detector", fontsize=8.5, y=-.06, color=INK)
h, l = ax[0].get_legend_handles_labels(); f.legend(h[::-1], l[::-1], loc="upper center", bbox_to_anchor=(.5, 1.11), ncol=2, frameon=False, handletextpad=.2); f.subplots_adjust(wspace=.42); save(f, "flagged")

# --- 5. rooms: score strips for two detectors, and share caught against room strength
dp = pathlib.Path(sys.argv[1]).parent / "dose.json"
if dp.exists():
    Z = json.load(open(dp)); LAB = {("test", "genuine", "clean"): "person", ("test", "genuine", "room"): "person, in a room", ("test", "genuine", "vocos"): "person, via vocoder", ("vctk", "genuine", "clean"): "person, studio (VCTK)", ("vctk", "genuine", "room"): "same, in a room",
        ("test", "chatterbox", "clean"): "Chatterbox clone", ("test", "chatterbox", "room"): "same, in a room", ("test", "f5", "clean"): "F5-TTS clone", ("test", "f5", "room"): "same, in a room", ("test", "qwen", "clean"): "Qwen3-TTS clone", ("test", "qwen", "room"): "same, in a room"}
    f, ax = plt.subplots(1, 3, figsize=(6.9, 2.75), gridspec_kw=dict(width_ratios=[1, 1, 1.3], wspace=.1)); YY = [0, 1, 2, 3.35, 4.35, 5.7, 6.7, 8.05, 9.05, 10.4, 11.4]
    for a, (d, q) in zip(ax, Z["strips"].items()):
        a.axvline(0, color=INK, lw=.8); a.axvline(q["threshold"], color=INK, lw=.8, ls=(0, (3, 2)))
        for y, (s, c, k, lo, md, hi) in zip(YY, q["rows"]): col = BLUE if c == "genuine" else ORANGE; a.plot([lo, hi], [y, y], color=col, lw=4.2, alpha=.32 if k == "clean" else .55, solid_capstyle="round"); a.plot(md, y, "o", color=col, ms=4.6, mec="white", mew=.7)
        a.set_ylim(12.1, -.7); a.set_xlim(-13.5, 13.5); a.set_xticks([-10, 0, 10]); a.set_title(nm(d), fontsize=8.6, color=INK, pad=4); a.set_xlabel("score (genuine $\\leftarrow\\ \\rightarrow$ synthetic)"); a.grid(axis="x", color=GRID, lw=.4); a.set_axisbelow(True); a.spines["left"].set_visible(False)
        a.set_yticks(YY, [LAB[tuple(r[:3])] for r in q["rows"]] if a is ax[0] else [""] * len(YY)); a.tick_params(axis="y", length=0, labelcolor=INK, labelsize=7.8)
    a = ax[2]; po = a.get_position(); a.set_position([po.x0 + .075, po.y0, po.width - .075, po.height])
    for c, col, mk, lab, dy in (("f5", ORANGE, "s", "F5-TTS", 3), ("chatterbox", ORANGE, "o", "Chatterbox", -5), ("qwen", ORANGE, "^", "Qwen3-TTS", 1), ("genuine", BLUE, "o", "people", -4)):
        v = np.array(Z["caught"][c]) * 100; a.plot(range(4), v[:, 0], "-", color=col, lw=1.3, marker=mk, ms=4.8, mec="white", mew=.6); a.vlines(range(4), v[:, 1], v[:, 2], color=col, lw=1.1, alpha=.6); a.annotate(lab, (3, v[3, 0]), xytext=(6, dy), textcoords="offset points", ha="left", va="center", fontsize=7.6, color=INK, annotation_clip=False, bbox=None if c == "genuine" else dict(fc="white", ec="none", pad=.6))
    a.set_xticks(range(4), ["<5", "5-10", "10-15", ">15"]); a.set_ylim(0, 104); a.set_xlim(-.25, 4.75); a.set_title("measured rooms, six models", fontsize=8.6, color=INK, pad=4); a.set_xlabel("direct / reverberant sound (dB)", x=.4); a.set_ylabel("flagged (%)", labelpad=1); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True)
    save(f, "rooms")
