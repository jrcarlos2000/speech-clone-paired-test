"""Missed clones and false alarms: familiar speech, unseen speech, real recordings. usage: figure.py <test.json> <x2.json> <outdir>"""
import sys, json, pathlib, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
A, B, O = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), pathlib.Path(sys.argv[3]); INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.linewidth": .6, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": .5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
G = A["group"]["da"]["flagged"]; inv = lambda e: dict(est=1 - e["est"], ci=[1 - e["ci"][1], 1 - e["ci"][0]]); E, T, R = B["ears"], B["test"], B["replay"]
P = [("LibriSpeech\n(speakers probably familiar)", [("clean audio", G["clean"]["genuine"], inv(G["clean"]["clones"])), ("simulated room", G["room"]["genuine"], inv(G["room"]["clones"])), ("measured rooms", G["measured"]["genuine"], inv(G["measured"]["clones"])), ("loudspeaker response", T["genuine"]["speaker"], inv(T["clones"]["speaker"]))]),
     ("EARS\n(not in the training list)", [(l, E[k]["fa_local"], E[k]["miss_local"]) for l, k in (("clean audio", "clean"), ("simulated room", "room"), ("measured rooms", "measured"), ("loudspeaker response", "speaker"))]),
     ("ReplayDF\n(really played and recorded)", [("before playing", R["fa_original"], None), ("after playing", R["fa_played"], R["miss"])])]
f, ax = plt.subplots(1, 3, figsize=(6.7, 1.75), gridspec_kw=dict(wspace=.12))
q = ax[2].get_position(); ax[2].set_position([q.x0 + .1, q.y0, q.width, q.height])
for a, (t, rows) in zip(ax, P):
    for i, (lab, fa, ms) in enumerate(rows):
        y = 3 - i; a.axhline(y, color=GRID, lw=.6, zorder=0)
        for e, c, m, o in ((fa, BLUE, "o", .13), (ms, ORANGE, "s", -.13)):
            if e: a.plot([100 * v for v in e["ci"]], [y + o] * 2, color=c, lw=1.6, solid_capstyle="butt", zorder=2); a.plot(100 * e["est"], y + o, m, color=c, ms=5.2, mec="white", mew=.8, zorder=3, label={BLUE: "people flagged as synthetic", ORANGE: "clones accepted as genuine"}[c] if a is ax[0] and i == 0 else None)
    a.set_yticks([3 - i for i in range(len(rows))], [r[0] if a is not ax[1] else "" for r in rows]); a.tick_params(axis="y", length=0, labelcolor=INK); a.set_xlim(0, 100); a.set_ylim(-.5, 3.5); a.set_xticks([0, 50, 100]); a.set_title(t, fontsize=8.5, color=INK, pad=4)
f.supxlabel("share of clips (%), six augmented detectors", fontsize=8.5, y=-.1, color=INK); f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.27), ncol=2, frameon=False, handletextpad=.3)
f.savefig(O / "x2.pdf", bbox_inches="tight", pad_inches=.02); f.savefig(O / "x2.png", dpi=170, bbox_inches="tight", pad_inches=.02)
