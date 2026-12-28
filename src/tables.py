"""Turns results/*.json into LaTeX tables and number macros, so no result in the paper is typed by hand.
usage: tables.py <results dir> <paper dir>"""
import re, sys, json, pathlib, numpy as np
RD, P = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); J = {k: json.load(open(RD / f"{k}.json")) for k in ("test", "dev", "vctk", "test_noex") if (RD / f"{k}.json").exists()}
R = J["test"]; D = R["det"]; NAME = {"aasist": "AASIST", "w2vS": "wav2vec2-small", "w2vL": "wav2vec2-large", "mms300": "MMS-300M", "mms1b": "MMS-1B", "xlsr1b": "XLS-R-1B", "xlsr2b": "XLS-R-2B"}
BB = [b for b in NAME if b != "aasist"]; DA = [b + "-da" for b in BB if b + "-da" in D]; ND = [b + "-nda" for b in BB if b + "-nda" in D]; CH = ["clean", "pipeline", "mp3", "opus", "phone", "room"]
TR = {"signal": "Signal features + LR", "xlsr-frozen": "Frozen XLS-R + LR", "aasist-ft": "AASIST, fine-tuned", "xlsr-ft": "XLS-R, fine-tuned"}
nm = lambda d: NAME[d.split("-")[0]]; f3 = lambda x: f"{x:.3f}"; f2 = lambda x: f"{x:.2f}"; pc = lambda x: f"{100 * x:.1f}"
def cell(e, f=f2): return f"{f(e['est'])} {{\\scriptsize[{f(e['ci'][0])}, {f(e['ci'][1])}]}}"
def pv(p, n=R["draws"]): return f"$<${10 ** np.ceil(np.log10(p * 1.0001)):.4f}".rstrip("0") if p < .001 else f3(p)
def w(n, s): (P / f"{n}.tex").write_text(re.sub(r"(?<=[ \[])-(?=\d)", "$-$", s) + "\n")   # true minus signs
def detrow(d, D=D):
    x = D[d]; fa = [q["est"] for q in x["fa"]]; ms = [q["est"] for q in x["miss"]]; cr = np.array(x["cross"])
    return f"{nm(d)} & {f3(x['auc_chain'][0]['est'])} & {f3(x['auc_mean']['est'])} & {f3(cr.min())} & {100 * np.mean(x['eer']):.1f} & {pc(fa[0])} & {pc(np.mean(fa[1:]))} & {pc(ms[0])} & {pc(np.mean(ms[1:]))} & {cell(x['CVR'])} \\\\"
def dettab(D):
    h = "\\begin{tabular}{@{}lrrrrrrrrl@{}}\\toprule\n & \\multicolumn{3}{c}{AUC} & EER & \\multicolumn{2}{c}{false alarms (\\%)} & \\multicolumn{2}{c}{misses (\\%)} & \\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\nDetector & clean & 6 chains & worst mix & (\\%) & clean & other 5 & clean & other 5 & $C/V$ [95\\% CI] \\\\ \\midrule\n"
    s = h + (detrow("aasist", D) + "\n" if "aasist" in D else "")
    for t, L in (("with augmentation", DA), ("without augmentation", ND)): s += f"\\addlinespace[2pt]\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{AntiDeepfake, {t}}}}}\\\\\n" + "\n".join(detrow(d, D) for d in L if d in D) + "\n"
    return s + "\\bottomrule\\end{tabular}"
w("tab_detectors", dettab(D))
if "vctk" in J: w("tab_vctk", dettab(J["vctk"]["det"]))
# hypotheses
H = R["hyp"]; s = "\\begin{tabular}{@{}llrll@{}}\\toprule\n & Contrast & Estimate [95\\% CI] & Holm $p$ & Verdict \\\\ \\midrule\n"
for i, k in enumerate(TR):
    h = H.get("H1-" + k)
    if h: s += f"H1{'abcd'[i]} & reversed-pairing AUC, 50\\% minus 95\\%: {TR[k]} & {cell(h, f3)} & {pv(h['p_holm'])} & {'supported' if h['p_holm'] < .05 and h['est'] > 0 else 'reversed' if h['p_holm'] < .05 else 'not supported'} \\\\\n"
for k, t in (("H2", "false alarms (points), other chains minus clean"), ("H3", "$C/V$, without minus with augmentation"), ("H4", "misses (points), mp3, phone and room minus clean")):
    if k in H: h = H[k]; g = pc if k in ("H2", "H4") else f3; s += f"{k} & {t} & {cell(h, g)} & {pv(h['p_holm'])} & {'supported' if h['p_holm'] < .05 and h['est'] > 0 else 'reversed' if h['p_holm'] < .05 else 'not supported'} \\\\\n"
w("tab_hyp", s + "\\bottomrule\\end{tabular}")
# clone quality
C = {"genuine": "Genuine", "chatterbox": "Chatterbox", "f5": "F5-TTS v1", "qwen": "Qwen3-TTS 1.7B"}; s = "\\begin{tabular}{@{}lrrrr@{}}\\toprule\nVersion & WER (\\%) & similarity to reference & to other speakers & median length (s) \\\\ \\midrule\n"
for c, t in C.items(): q = R["quality"][c]; s += f"{t} & {pc(q['wer'])} & {f2(q['sim'])} & {f2(q['sim_other'])} & {q['dur']:.1f} \\\\\n"
w("tab_quality", s + "\\bottomrule\\end{tabular}")
# AUC per chain, per cloner
s = "\\begin{tabular}{@{}l" + "r" * 9 + "@{}}\\toprule\n & \\multicolumn{6}{c}{everyday chain (three systems pooled)} & \\multicolumn{3}{c}{system (six chains)} \\\\ \\cmidrule(lr){2-7}\\cmidrule(l){8-10}\nDetector & " + " & ".join(CH) + " & Chatterbox & F5 & Qwen3 \\\\ \\midrule\n"
for t, L in ((None, ["aasist"]), ("with augmentation", DA), ("without augmentation", ND)):
    if t: s += f"\\addlinespace[2pt]\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{AntiDeepfake, {t}}}}}\\\\\n"
    for d in L:
        if d in D: a = np.array(D[d]["auc"]); s += f"{nm(d)} & " + " & ".join(f3(x) for x in list(a.mean(0)) + list(a.mean(1))) + " \\\\\n"
w("tab_auc", s + "\\bottomrule\\end{tabular}")
# confounded training
s = "\\begin{tabular}{@{}lrlll@{}}\\toprule\nDetector & matched (\\%) & same pairing & both on one chain & pairing reversed \\\\ \\midrule\n"
for i, (k, t) in enumerate(TR.items()):
    if k not in R["train"]: continue
    rh = [r for r in ("0.5", "0.75", "0.9", "0.95", "0.99", "1.0") if r in R["train"][k]]
    for j, r in enumerate(rh): x = R["train"][k][r]; s += f"{t if j == 0 else ''} & {100 * float(r):.0f} & " + " & ".join(cell(x[q], f3) for q in ("aligned", "same", "swapped")) + " \\\\\n"
    s += "\\addlinespace[3pt]\n"
w("tab_train", s + "\\bottomrule\\end{tabular}")
# replications of the hypotheses
s = "\\begin{tabular}{@{}l" + "l" * 3 + "@{}}\\toprule\nContrast & Test (primary) & Test, no exclusions & VCTK \\\\ \\midrule\n"
for k in ["H1-" + t for t in TR] + ["H2", "H3", "H4"]:
    if k in H: s += (("H1 " + TR[k[3:]]) if k.startswith("H1") else {"H2": "H2 false alarms (points)", "H3": "H3 $C/V$", "H4": "H4 misses (points)"}[k]) + " & " + " & ".join(cell(J[j]["hyp"][k], pc if k in ("H2", "H4") else f3) if j in J and k in J[j]["hyp"] else "" for j in ("test", "test_noex", "vctk")) + " \\\\\n"
w("tab_repl", s + "\\bottomrule\\end{tabular}")
if (RD / "itw.json").exists():
    I = json.load(open(RD / "itw.json")); FL = json.load(open(RD / "shift.json")).get("itw_full", {}); s = "\\begin{tabular}{@{}lrrrr@{\\hspace{2em}}rrr@{}}\\toprule\n & \\multicolumn{4}{c}{with augmentation} & \\multicolumn{3}{c}{without} \\\\ \\cmidrule(r{2em}){2-5}\\cmidrule{6-8}\nDetector & published & full length & window & levelled & published & window & levelled \\\\ \\midrule\n"
    v = lambda d, full=False: f"{I[d]['published']:.2f} & " + (f"{FL[d]:.1f} & " if full and d in FL else " & " if full else "") + f"{I[d]['raw']:.1f} & {I[d]['level']:.1f}" if d in I else " & & "
    for b in BB: s += f"{NAME[b]} & {v(b + '-da', True)} & {v(b + '-nda')} \\\\\n"
    w("tab_itw", s + f"AASIST & & & & & {v('aasist')} \\\\\n\\bottomrule\\end{{tabular}}")
KE = ["encodec", "vocos", "perth", "reverb", "noise", "measured"]; HE = ["EnCodec", "Vocos", "Perth", "reverb.", "noise", "measured"]
s = "\\begin{tabular}{@{}l" + "r" * 12 + "@{}}\\toprule\n & \\multicolumn{6}{c}{false alarms (\\%)} & \\multicolumn{6}{c}{misses (\\%)} \\\\ \\cmidrule(lr){2-7}\\cmidrule(l){8-13}\nDetector & " + " & ".join(HE * 2) + " \\\\ \\midrule\n"
for t, L in ((None, ["aasist"]), ("with augmentation", DA), ("without augmentation", ND)):
    if t: s += f"\\addlinespace[2pt]\\multicolumn{{13}}{{@{{}}l}}{{\\emph{{AntiDeepfake, {t}}}}}\\\\\n"
    for d in L:
        if d in D: x = D[d]["explore"]; g = lambda q: [pc(x[q][x["chains"].index(k)]) if k in x["chains"] else "" for k in KE]; s += f"{nm(d)} & " + " & ".join(g("fa") + g("miss")) + " \\\\\n"
w("tab_neural", s + "\\bottomrule\\end{tabular}")
if (RD / "remedy.json").exists():
    M = json.load(open(RD / "remedy.json")); CO = [("test:clean", "clean"), ("test:phone", "phone"), ("test:room", "room"), ("test:measured", "measured"), ("vctk:clean", "clean"), ("vctk:room", "room")]
    s = "\\begin{tabular}{@{}l" + "r@{\\,/\\,}l" * 6 + "@{}}\\toprule\n & \\multicolumn{8}{c}{LibriSpeech test} & \\multicolumn{4}{c}{VCTK} \\\\ \\cmidrule(lr){2-9}\\cmidrule(l){10-13}\nDetector & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{t}}}" for _, t in CO) + " \\\\ \\midrule\n"
    for k, t in (("public", "Public, six augmented models"), ("clean", "Probe, trained on clean audio"), ("no room", "Probe, trained on five chains, no room"), ("six", "Probe, trained on six chains")):
        s += t + " & " + " & ".join(f"{100 * M[k]['mean'][c]['fa']['est']:.0f} & {100 * M[k]['mean'][c]['miss']['est']:.0f}" for c, _ in CO) + " \\\\\n"
    w("tab_remedy", s + "\\bottomrule\\end{tabular}")
if (RD / "shift.json").exists():
    Z0 = json.load(open(RD / "shift.json")); Z = Z0["shift"]; k6 = ["pipeline", "mp3", "opus", "phone", "room"]; e6 = ["reverb", "noise", "measured", "encodec", "vocos", "perth"]; hd = {"reverb": "reverb.", "encodec": "EnCodec", "vocos": "Vocos", "perth": "Perth"}
    s = "\\begin{tabular}{@{}lr" + "r" * 11 + "@{}}\\toprule\n & above genuine & \\multicolumn{5}{c}{everyday chains} & \\multicolumn{3}{c}{parts of a room} & \\multicolumn{3}{c}{neural} \\\\ \\cmidrule(lr){3-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-13}\n & on clean audio & " + " & ".join(hd.get(k, k) for k in k6 + e6) + " \\\\ \\midrule\n"
    for c, t in (("genuine", "Genuine speech"), ("chatterbox", "Chatterbox clones"), ("f5", "F5-TTS clones"), ("qwen", "Qwen3-TTS clones")): s += t + (" & " if c == "genuine" else f" & ${Z0['start'][c]['est']:.2f}$ & ") + ("& " if c == "genuine" else "") + " & ".join(f"${Z[c][k]['est']:+.2f}$" for k in k6 + e6) + " \\\\\n"
    w("tab_shift", s + "\\bottomrule\\end{tabular}")
if (RD / "remedy.json").exists():
    CO = [("test:" + k, k) for k in ("clean", "phone", "room", "measured", "vocos")] + [("vctk:clean", "clean"), ("vctk:room", "room")]; NS = dict(chatterbox="Chatterbox", f5="F5-TTS", qwen="Qwen3-TTS")
    s = "\\begin{tabular}{@{}ll" + "r@{\\,/\\,}l" * 7 + "@{}}\\toprule\n & & \\multicolumn{10}{c}{LibriSpeech test} & \\multicolumn{4}{c}{VCTK} \\\\ \\cmidrule(lr){3-12}\\cmidrule(l){13-16}\nDetector & Tested on & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{t}}}" for _, t in CO) + " \\\\ \\midrule\n"
    for k, t in (("public", "Public, augmented"), ("clean", "Probe, clean audio"), ("no room", "Probe, five chains"), ("six", "Probe, six chains")):
        for j, c in enumerate(SYS := ("chatterbox", "f5", "qwen")): s += (t if j == 0 else "") + " & " + NS[c] + " & " + " & ".join(f"{100 * M[k][c][x]['fa']['est']:.0f} & {100 * M[k][c][x]['miss']['est']:.0f}" for x, _ in CO) + " \\\\\n"
        s += "\\addlinespace[2pt]\n"
    w("tab_probe", s + "\\bottomrule\\end{tabular}")
if (RD / "matched_fa.json").exists():
    M5 = json.load(open(RD / "matched_fa.json")); s = "\\begin{tabular}{@{}lrrr@{}}\\toprule\nDetector & clean & room & measured \\\\ \\midrule\n"
    for k, t in (("public", "Public, six augmented models"), ("clean", "Probe, trained on clean audio"), ("no room", "Probe, trained on five chains, no room"), ("six", "Probe, trained on six chains")): s += t + " & " + " & ".join(cell(M5[k][c]["0.05"], lambda x: f"{100 * x:.0f}") for c in ("clean", "room", "measured")) + " \\\\\n"
    w("tab_matched", s + "\\bottomrule\\end{tabular}")
if (RD / "fulllen.json").exists():
    F = json.load(open(RD / "fulllen.json")); s = "\\begin{tabular}{@{}lrrrrrrrr@{}}\\toprule\n & \\multicolumn{4}{c}{clean} & \\multicolumn{4}{c}{room} \\\\ \\cmidrule(lr){2-5}\\cmidrule(l){6-9}\n & \\multicolumn{2}{c}{window} & \\multicolumn{2}{c}{whole clip} & \\multicolumn{2}{c}{window} & \\multicolumn{2}{c}{whole clip} \\\\\nDetector & FA & miss & FA & miss & FA & miss & FA & miss \\\\ \\midrule\n"
    KF = [f"{w_}.{k}.{q}" for k in ("clean", "room") for w_ in ("window", "whole") for q in ("fa", "miss")]
    for d in DA:
        if d in F["models"]: s += f"{nm(d)} & " + " & ".join(pc(F[k]["by_model"][F["models"].index(d)]) for k in KF) + " \\\\\n"
    s += "\\midrule\nMean & " + " & ".join(pc(F[k]["est"]) for k in KF) + " \\\\\n"; w("tab_full", s + "\\bottomrule\\end{tabular}")
print("tables written:", sorted(p.name for p in P.glob("tab_*.tex")))
# ---- second experiment
if (RD / "x2.json").exists():
    X = json.load(open(RD / "x2.json")); q0 = lambda x: f"{100 * x:.0f}"; HX = X["hyp"]; pX = lambda p: pv(p, X["draws"])
    T7 = [("X1", "EARS, local threshold: misses (points), simulated room minus clean", pc), ("X2", "EARS, local threshold: misses (points), loudspeaker response minus clean", pc), ("X3", "LibriSpeech, fixed threshold: misses (points), loudspeaker response minus clean", pc), ("X4", "ReplayDF, fixed threshold: false alarms (points), played minus original", pc),
          ("X5", "real recordings against convolution: rank correlation over setups", f2), ("X6", "ReplayDF, equal false alarms: misses (points), probe without minus with rooms", pc), ("X7", "ReplayDF, equal false alarms: misses (points), network without minus with rooms", pc)]
    DG = "$^{\\dagger}$"
    w("tab_x2hyp", "\\begin{tabular}{@{}llrll@{}}\\toprule\n & Contrast & Estimate [95\\% CI] & Holm $p$ & Verdict \\\\ \\midrule\n" + "".join(f"{k}{DG if k in ('X2', 'X3', 'X5') else ''} & {t} & {cell(HX[k], f)} & {pX(HX[k]['p_holm'])} & {'supported' if HX[k]['p_holm'] < .05 and HX[k]['est'] > 0 else 'reversed' if HX[k]['p_holm'] < .05 else 'not supported'} \\\\\n" for k, t, f in T7) + "\\bottomrule\\end{tabular}")
    VS = [("clean", "clean audio only", "clean"), ("no room", "five chains, no room", "noroom"), ("six", "the same and simulated rooms", "six"), ("mit", "the same and measured rooms", "mit")]; dash = lambda e: cell(e, q0) if e and e["est"] == e["est"] else "--"
    MQ = json.load(open(RD / "matched_fa.json")); m5 = lambda n, k: cell(MQ[n][k]["0.05"], q0) if n in MQ and k in MQ[n] else "--"                              # LibriSpeech, first experiment, held-out systems
    s = "\\begin{tabular}{@{}llrrrrr@{}}\\toprule\n & & ReplayDF & \\multicolumn{2}{c}{EARS} & \\multicolumn{2}{c}{LibriSpeech} \\\\ \\cmidrule(lr){3-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nDetector & Training audio & really played & sim. room & measured & sim. room & measured \\\\ \\midrule\n" + f"\\multicolumn{{2}}{{@{{}}l}}{{Public, six augmented models}} & {cell(X['replay']['miss_matched']['0.05'], q0)} & {cell(X['matched']['room'], q0)} & {cell(X['matched']['measured'], q0)} & {m5('public', 'room')} & {m5('public', 'measured')} \\\\\n"
    for j, (a, t, b) in enumerate(VS): q = X["probe"][a]; s += ("\\addlinespace[2pt]Probe" if j == 0 else "") + f" & {t} & {cell(q['replay']['0.05'], q0)} & {cell(q['ears']['room'], q0)} & {cell(q['ears']['measured'], q0)} & {m5(a, 'room')} & {m5(a, 'measured')} \\\\\n"
    for j, (a, t, b) in enumerate(VS): n = X["net"][b]; h = n["hold"]; s += ("\\addlinespace[2pt]Fine-tuned" if j == 0 else "") + f" & {t} & {cell(n['replay']['0.05'], q0)} & {dash(h.get('ears_room'))} & {dash(h.get('ears_measured'))} & {dash(h.get('test_room'))} & {dash(h.get('test_measured'))} \\\\\n"
    w("tab_x2rooms", s + "\\bottomrule\\end{tabular}")
    CD = json.load(open(RD / "x2_colour.json"))["det"]
    s = "\\begin{tabular}{@{}l" + "r" * 10 + "@{}}\\toprule\n & \\multicolumn{4}{c}{ReplayDF} & \\multicolumn{4}{c}{EARS} & \\multicolumn{2}{c}{LibriSpeech,} \\\\ \\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n & \\multicolumn{2}{c}{false alarms} & \\multicolumn{2}{c}{misses, played} & FA & \\multicolumn{3}{c}{misses, local threshold} & \\multicolumn{2}{c}{loudsp. colour} \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-6}\\cmidrule(lr){7-9}\\cmidrule(l){10-11}\nDetector & original & played & fixed & equal FA & fixed & clean & sim. room & measured & FA & miss \\\\ \\midrule\n"
    for t, L in ((None, ["aasist"]), ("with augmentation", DA), ("without augmentation", ND)):
        if t: s += f"\\addlinespace[2pt]\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{AntiDeepfake, {t}}}}}\\\\\n"
        for d in L: e, r, z = X["ears_det"][d], X["replay_det"][d], CD[d]["colour"]; s += f"{nm(d)} & " + " & ".join(q0(v) for v in [r["fa_original"]["est"], r["fa_played"]["est"], r["miss"]["est"], r["miss_matched"]["est"], e["fa"][0]["est"]] + [e["miss_local"][i]["est"] for i in (0, 5, 6)] + z[:2]) + " \\\\\n"
    w("tab_x2det", s + "\\bottomrule\\end{tabular}")
