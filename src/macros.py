"""Every number quoted in the text, as \\N{key}. usage: macros.py <results dir> <paper dir> [--gpu hours cost]"""
import sys, json, pathlib, numpy as np
RD, P = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); L = lambda k: json.load(open(RD / f"{k}.json")) if (RD / f"{k}.json").exists() else None
R, DEV, NX, VC, IH, I = (L(k) for k in ("test", "dev", "test_noex", "vctk", "inhouse", "itw")); D = R["det"]; BB = ["w2vS", "w2vL", "mms300", "mms1b", "xlsr1b", "xlsr2b"]; N = {}
EV = ["clean", "pipeline", "mp3", "opus", "phone", "room"]; SY = ["chatterbox", "f5", "qwen"]; HARD = [2, 4, 5]
p0 = lambda x: (lambda s: "0" if s == "-0" else s)(f"{100 * x:.0f}"); p1 = lambda x: f"{100 * x:.1f}"; f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"
def put(k, e, f): N[k] = f(e["est"]); N[k + ".ci"] = f"{f(e['ci'][0])} to {f(e['ci'][1])}"
def rng(k, v, f): v = [x for x in v if x is not None]; N[k + ".min"], N[k + ".max"], N[k + ".mean"] = f(min(v)), f(max(v)), f(float(np.mean(v)))
def block(tag, J):
    for g, G in J["group"].items():
        for ch, q in G["flagged"].items():
            for c, e in q.items():
                put(f"{tag}{g}.{ch}.{c}", e, p0)
                m = dict(est=1 - e["est"], ci=[1 - e["ci"][1], 1 - e["ci"][0]]); put(f"{tag}{g}.{ch}.{c}.miss", m, p0)
        A = [b + "-" + g for b in BB if b + "-" + g in J["det"]]; X = J["det"]
        rng(f"{tag}{g}.auc", [X[d]["auc_mean"]["est"] for d in A], f2); rng(f"{tag}{g}.aucclean", [X[d]["auc_chain"][0]["est"] for d in A], f2); rng(f"{tag}{g}.cvr", [X[d]["CVR"]["est"] for d in A], f2)
        rng(f"{tag}{g}.cvrclone", [X[d]["CVR_clone"]["est"] for d in A], f2); rng(f"{tag}{g}.worst", [np.min(X[d]["cross"]) for d in A], f2); rng(f"{tag}{g}.eer", [np.mean(X[d]["eer"]) for d in A], p1)
        for i, s in enumerate(SY):
            rng(f"{tag}{g}.auc.{s}", [np.mean(X[d]["auc"][i]) for d in A], f2); rng(f"{tag}{g}.zero.{s}", [X[d]["above_zero"][i + 1][0] for d in A], p0); rng(f"{tag}{g}.cvr.{s}", [X[d]["CVR_system"][i]["est"] for d in A], f2)
        rng(f"{tag}{g}.zero.genuine", [X[d]["above_zero"][0][0] for d in A], p0); rng(f"{tag}{g}.ratio", [X[d]["C_clone"]["est"] / X[d]["C"]["est"] for d in A], lambda x: f"{x:.0f}")
        rng(f"{tag}{g}.fa5", [np.mean([q["est"] for q in X[d]["fa"][1:]]) for d in A], p0); rng(f"{tag}{g}.miss.clean", [X[d]["miss"][0]["est"] for d in A], p0); rng(f"{tag}{g}.miss.room", [X[d]["miss"][5]["est"] for d in A], p0)
        for k in X[A[0]]["explore"]["chains"]:
            for w in ("fa", "miss"): rng(f"{tag}{g}.{w}.{k}", [X[d]["explore"][w][X[d]["explore"]["chains"].index(k)] for d in A if k in X[d]["explore"]["chains"]], p0)
        for ch, i in zip(EV, range(6)):
            rng(f"{tag}{g}.fa.{ch}", [X[d]["fa"][i]["est"] for d in A], p0); rng(f"{tag}{g}.eer.{ch}", [X[d]["eer"][i] for d in A], p0); rng(f"{tag}{g}.aucch.{ch}", [X[d]["auc_chain"][i]["est"] for d in A], f2)
            for j, c in enumerate(["genuine"] + SY): rng(f"{tag}{g}.zero.{c}.{ch}", [X[d]["above_zero"][j][i] for d in A], p0)
            rng(f"{tag}{g}.zero.clones.{ch}", [np.mean([X[d]["above_zero"][j][i] for j in (1, 2, 3)]) for d in A], p0)
        for k in X[A[0]]["explore"]["chains"]:
            E = [X[d]["explore"] for d in A if k in X[d]["explore"]["chains"]]
            for j, c in enumerate(["genuine"] + SY): rng(f"{tag}{g}.zero.{c}.{k}", [e["above_zero"][j][e["chains"].index(k)] for e in E], p0)
    a = J["det"]["aasist"]; put(tag + "aasist.cvr", a["CVR"], f2); put(tag + "aasist.auc", a["auc_mean"], f2); N[tag + "aasist.fa5"] = p0(np.mean([q["est"] for q in a["fa"][1:]])); N[tag + "aasist.worst"] = f2(np.min(a["cross"]))
    for h, e in J["hyp"].items(): put(tag + h, e, p1 if h in ("H2", "H4") else f3); N[tag + h + ".neg"] = (p1 if h in ("H2", "H4") else f3)(-e["est"]); N[tag + h + ".negci"] = " to ".join((p1 if h in ("H2", "H4") else f3)(-x) for x in e["ci"][::-1])
    for t, T in J["train"].items():
        for r, q in T.items():
            if r == 'conditions': N[f'{tag}{t}.runs'] = str(len(q['0.95'])); continue
            for k in ("aligned", "same", "swapped"): put(f"{tag}{t}.{round(100 * float(r))}.{k}", q[k], f3)
            N[f"{tag}{t}.{round(100 * float(r))}.runmin"], N[f"{tag}{t}.{round(100 * float(r))}.runmax"] = f2(min(q["runs"])), f2(max(q["runs"]))
block("", R)
for t, J in (("dev:", DEV), ("vctk:", VC), ("noex:", NX)):
    if J: block(t, J)
for c, q in R["quality"].items(): N[f"wer.{c}"], N[f"sim.{c}"], N[f"simother.{c}"] = p1(q["wer"]), f2(q["sim"]), f2(q["sim_other"])
for J, t in ((R, "test"), (DEV, "dev"), (VC, "vctk")):
    if J: N[f"kept.{t}"], N[f"all.{t}"] = map(str, J["kept"][t]); N[f"spk.{t}"] = str(J["speakers"]); N[f"drop.{t}"] = str(J["kept"][t][1] - J["kept"][t][0])
RM = L("remedy"); RF = L("remedy_full")
for TT, RR in (("probe", RM), ("probefull", RF)):
    for k, v in (RR or {}).items():
        if k == "n_dev": continue
        for h, C in v.items():
            if h == "models": continue
            for c, q in C.items():
                for n, e in q.items(): put(f"{TT}.{k.replace(' ', '')}.{h}.{c}.{n}", e, f2 if n == "auc" else p0)
if RF: N["probefull.n"] = str(RF["n_dev"])
if RM: N["probe.clean.qwen.test:clean.caught"] = p0(1 - RM["clean"]["qwen"]["test:clean"]["miss"]["est"])
SH = L("shift")
if SH:
    for c, v in SH["shift"].items():
        for k, e in v.items(): N[f"shift.{c}.{k}"] = f"${e['est']:+.2f}$"
    for c, e in SH["start"].items(): N[f"start.{c}"] = f2(e["est"])
    N["shift.corpus"] = f"${SH['corpus']:+.2f}$"
    N["shift.halfwidth"] = f2(max((e["ci"][1] - e["ci"][0]) / 2 for v in SH["shift"].values() for e in v.values())); rng("itwfa", [v for d, v in SH["itw_flagged"].items() if d.endswith("-da")], p0)
    if "itw_full" in SH: rng("itwfull", [v / 100 for v in SH["itw_full"].values()], p1); N["itwlen.median"], N["itwlen.short"] = f"{SH['itw_len'][0]:.1f}", p0(SH["itw_len"][1])
for g in ("da", "nda"):
    for q in ("V", "C"): N[f"{g}.{q}.mean"] = f2(np.mean([D[b + "-" + g][q]["est"] for b in BB]))
QC = {(q["uid"], q["cls"]): q for q in map(json.loads, open(RD.parent / "cache/box/qc.jsonl"))}
def bad(u, c): g, x = QC[u, "genuine"], QC[u, c]; return x["wer"] - g["wer"] > .3 or not .5 <= x["dur"] / g["dur"] <= 2
import csv
TU = [r["uid"] for r in csv.DictReader(open(RD.parent / "manifest.csv")) if r["role"] == "target" and r["split"] == "test"]; N["drop.f5"] = str(sum(bad(u, "f5") for u in TU)); print("dropped by system", {c: sum(bad(u, c) for u in TU) for c in SY})
WI = L("window")
if WI:
    for a, v in WI.items():
        N[f"win.{a}.kept"], N[f"win.{a}.full"] = map(str, v["n"])
        for t in ("kept", "full"):
            for c, q in v[t].items(): N[f"win.{a}.{t}.{c}.fa"], N[f"win.{a}.{t}.{c}.miss"] = p0(q["fa"]), p0(q["miss"])
    for t, v in WI["vctk"].get("genuine_fa", {}).items(): N[f"win.vctk.g{t}.n"] = str(v[0]); rng(f"win.vctk.g{t}", v[1:], p0)
MF = L("matched_fa")
if MF:
    for n, v in MF.items():
        for k, q in v.items():
            for fa, e in q.items(): put(f"mfa.{n.replace(' ', '')}.{k}.{round(100 * float(fa))}", e, p0)
SV = L("shift_vctk")
if SV:
    for c, v in SV["vctk"].items():
        for k, e in v.items(): N[f"vshift.{c}.{k}"] = f"${e['est']:+.2f}$"
DO = L("dose")
if DO:
    for c, v in DO["caught"].items():
        for j, e in enumerate(v): N[f"dose.{c}.{j}"], N[f"dose.{c}.{j}.ci"] = p0(e[0]), f"{p0(e[1])} to {p0(e[2])}"
    for j, x in enumerate(DO["drr"]): N[f"drr.{j}"] = f"{x:.0f}"
    for j, x in enumerate(DO["t60"]): N[f"t60.{j}"] = f"{x:.1f}"
import itertools
PM = list(itertools.permutations(range(6), 2)); T3 = [PM.index(x) for x in ((2, 3), (0, 5), (0, 4))]   # the three ordered pairs of the fine-tuned networks
for t in ("signal", "xlsr-frozen"): N[f"pairs3.{t}"] = f3(float(np.mean([R["train"][t]["0.95"]["runs"][i] for i in T3])))
if "xlsr-ft" in R["train"]:
    FT = [(c[0], v) for t in ("aasist-ft", "xlsr-ft") for c, v in zip(R["train"][t]["conditions"]["0.95"], R["train"][t]["0.95"]["runs"])]
    rng("ft.95.aligned", [R["train"][t]["0.95"]["aligned"]["est"] for t in ("aasist-ft", "xlsr-ft")], f2); rng("ftpair.near", [v for c, v in FT if c == "mp3-opus"], f2); rng("ftpair.far", [v for c, v in FT if c != "mp3-opus"], f2); N["ft.95.swapped"] = f2(np.mean([R["train"][t]["0.95"]["swapped"]["est"] for t in ("aasist-ft", "xlsr-ft")]))
for t in ("aasist", "xlsr"):
    for r in ("0.5", "0.95"):
        LS = [float(np.mean(np.load(f)["loss"][-54:])) for f in sorted((RD.parent / "cache/box/train" / t).glob(f"*rho{r}__*.npz"))]
        if LS: rng(f"loss.{t}.{round(100 * float(r))}", LS, f2)
FL = L("fulllen")
if FL:
    N["full.n"] = str(FL["sentences"])
    for k, e in FL.items():
        if isinstance(e, dict): put(f"full.{k}", e, f2 if k.endswith("auc") else p0)
if I:
    rng("itw.fake", [I[d]["zero"][1] for d in I if d.endswith("-da")], p0); rng("itw.genuine", [I[d]["zero"][0] for d in I if d != "aasist"], p1)
if I and SH and "itw_full" in SH: rng("itwgap", [I[d]["published"] - v for d, v in SH["itw_full"].items()], lambda x: f"{x:.1f}")
if VC: N["vctk:da.fa.clean.floor"] = str(int(float(N["vctk:da.fa.clean.min"]) // 5 * 5))
QT = f"This left {N['kept.test']} of {N['all.test']} test sentences and {N['kept.dev']} of {N['all.dev']} development sentences" + (f", and {N['kept.vctk']} of {N['all.vctk']} from VCTK" if VC else "") + "; Appendix~\\ref{app:repl} repeats the tests without exclusions."
# ---- second experiment
X = L("x2")
if X:
    SG = lambda x: f"{100 * x:+.0f}"; EQ = {"clean", "room", "measured", "speaker"}
    N["x2.n"], N["x2.all"], N["x2.spk"] = map(str, X["kept"]["ears"]); N["x2.unscripted"], N["x2.read"] = str(X["ears_kept_by_style"]["unscripted"][0]), str(X["ears_kept_by_style"]["read"][0])
    for k, v in X["ears"].items():
        for q, e in v.items(): put(f"x2.ears.{k}.{q}", e, p0)
    for c, v in X["test"].items():
        for k, e in v.items(): put(f"x2.test.{c}.{k}", e, p0); put(f"x2.test.{c}.{k}.missed", dict(est=1 - e["est"], ci=[1 - e["ci"][1], 1 - e["ci"][0]]), p0)
    for k, e in X["matched"].items(): put(f"x2.mfa.{k}", e, p0)
    R2 = X["replay"]; [put(f"x2.replay.{k}", R2[k], p0) for k in ("fa_played", "fa_original", "miss", "miss_at_original")]; [put(f"x2.replay.mfa.{round(100 * float(f))}", e, p0) for f, e in R2["miss_matched"].items()]; N["x2.replay.auc"], N["x2.replay.eer"], N["x2.replay.setups"], N["x2.replay.originals"] = f2(R2["auc_mean"]), p0(R2["eer_mean"]), str(R2["setups"]), f"{R2['originals']:,}"
    put("x2.replay.samelength", R2["change_same_length"], p0); N["x2.replay.samelength.n"] = f"{R2['change_same_length']['n']:,}"; rng("x2.replay.byreader", [e["est"] for e in R2["change_by_reader"].values()], p0)
    ED = [X["ears_det"][d] for d in X["ears_det"] if d.endswith("-da")]; rng("x2.ears.cvr", [v["CVR"]["est"] for v in ED], f2)
    for q in ("unscripted", "read"): N[f"x2.ears.{q}.fa"], N[f"x2.ears.{q}.miss_matched_room"] = (p0(np.mean([v["style"][q][k]["est"] for v in ED])) for k in ("fa", "miss_matched_room"))
    for a in ("bark", "vits", "xtts_v1.1", "xtts_v2"): N[f"x2.replay.arch.{a}"] = p0(np.mean([X["replay_det"][d]["miss_arch"][a] for d in X["replay_det"] if d.endswith("-da")]))
    rng("x2.probe.auc", [X["probe"][n]["auc"]["est"] for n in ("clean", "no room", "six", "mit")], f2); rng("x2.net.auc", [X["net"][n]["auc"]["est"] for n in ("clean", "noroom", "six", "mit")], f2)
    A2 = X["agreement"]; [put(f"x2.agree.{k}", A2[k], f2) for k in ("clones", "genuine", "genuine_change")]; [put(f"x2.agree.drr.{k}", e, f2) for k, e in A2["drr_only"].items()]; N["x2.agree.n"], N["x2.agree.ceiling"], N["x2.agree.real"], N["x2.agree.convolved"] = str(A2["n"]), f2(A2["reliability"]["ceiling"]), f2(A2["reliability"]["real"]), f2(A2["reliability"]["convolved"])
    for n in ("clean", "no room", "six", "mit"):
        q = X["probe"][n]; m = n.replace(" ", ""); put(f"x2.probe.{m}.auc", q["auc"], f2); [put(f"x2.probe.{m}.replay.{round(100 * float(f))}", e, p0) for f, e in q["replay"].items()]; [put(f"x2.probe.{m}.ears.{k}", e, p0) for k, e in q["ears"].items()]; put(f"x2.probe.{m}.test", q["test_speaker"], p0)
    for k, e in X["probe"]["room_gain"]["ears"].items(): put(f"x2.probe.gain.ears.{k}", e, p0)
    put("x2.probe.gain.replay.5", X["probe"]["room_gain"]["replay"]["0.05"], p0); N["x2.X6.neg"] = p0(-X["hyp"]["X6"]["est"]); N["x2.X6.neg.ci"] = f"{p0(-X['hyp']['X6']['ci'][1])} to {p0(-X['hyp']['X6']['ci'][0])}"
    for n in ("clean", "noroom", "six", "mit"):
        for k, e in X["net"][n].items():
            if isinstance(e, dict) and "est" in e: put(f"x2.net.{n}.{k}", e, f2 if k == "auc" else p0)
        [put(f"x2.net.{n}.replay.{round(100 * float(f))}", e, p0) for f, e in X["net"][n]["replay"].items()]; [put(f"x2.net.{n}.hold.{k}", e, p0) for k, e in X["net"][n]["hold"].items() if e["est"] == e["est"]]; rng(f"x2.net.{n}.seeds", X["net"][n]["by_seed"], p0)
    for n, v in X["net"]["diff"].items():
        m = n.replace(" ", ""); [put(f"x2.netdiff.{m}.{round(100 * float(f))}", e, p0) for f, e in v["replay"].items()]; put(f"x2.netdiff.{m}.auc", v["auc"], f2); [put(f"x2.netdiff.{m}.{k}", e, p0) for k, e in v["hold"].items() if e["est"] == e["est"]]
    N["x2.net.seeds"], N["x2.net.holdseeds"] = str(len(X["net"]["seeds"])), str(len(X["net"]["hold_blocks"]) // 3)
    for h, e in X["hyp"].items(): put(f"x2.{h}", e, f2 if h == "X5" else p0); N[f"x2.{h}.p"] = "<0.001" if e["p_holm"] < .001 else f"{e['p_holm']:.3f}"
    for k, e in X["setup_sensitivity"].items(): put(f"x2.sens.{k}", e, p0)
    for g in ("da", "nda"):
        for k, i in dict(clean=0, room=5, measured=6, speaker=7).items():
            for q in ("fa", "miss", "fa_local", "miss_local"): rng(f"x2:{g}.{q}.{k}", [X["ears_det"][d][q][i]["est"] for d in X["ears_det"] if d.endswith("-" + g)], p0)
        for q in ("fa_played", "fa_original", "miss", "miss_matched"): rng(f"x2:{g}.replay.{q}", [X["replay_det"][d][q]["est"] for d in X["replay_det"] if d.endswith("-" + g)], p0)
        rng(f"x2:{g}.cvr", [X["ears_det"][d]["CVR"]["est"] for d in X["ears_det"] if d.endswith("-" + g)], f2)
    for s_ in ("unscripted", "read"):
        for q in ("fa", "miss", "miss_room", "miss_matched_clean", "miss_matched_room"): N[f"x2.style.{s_}.{q}"] = p0(np.mean([X["ears_det"][d]["style"][s_][q]["est"] for d in X["ears_det"] if d.endswith("-da")]))
    for c, v in X["quality"].items(): N[f"x2.q.{c}.wer"], N[f"x2.q.{c}.sim"], N[f"x2.q.{c}.other"] = p1(v["wer"]), f2(v["sim"]), f2(v["sim_other"])
XC = L("x2_colour")
if XC:
    for g, V_ in XC["groups"].items():
        for n, v in V_.items():
            for k, e in v.items(): put(f"x2c.{g}.{n}.{k}", e, p0)
            if g != "aasist": rng(f"x2c.{g}.{n}.fa.range", [XC["det"][d][n][0] for d in XC["det"] if d.endswith("-" + g)], p0); rng(f"x2c.{g}.{n}.miss.range", [XC["det"][d][n][1] for d in XC["det"] if d.endswith("-" + g)], p0)
    put("x2c.agree.genuine", XC["agreement"]["genuine_change"], f2); put("x2c.agree.clones", XC["agreement"]["clones"], f2); rng("x2c.ratio", XC["agreement"]["mean_shift_ratio"], f2)
XK = L("x2_controls")
if XK:                                                                                               # why is clean EARS speech flagged? (exploratory)
    for g in ("da", "nda", "aasist"):
        for k, v in XK[g].items():
            if k != "models": put(f"x2k.{g}.{k}", v["fa"], p0); put(f"x2k.{g}.{k}.zero", v["zero"], p0); rng(f"x2k.{g}.{k}.range", v["by_model"], p0)
G = json.load(open(RD / "gpu.json")) if (RD / "gpu.json").exists() else dict(hours="??", cost="??")
OLD = dict(nTest=N["kept.test"], nDet="17", keptText=QT.replace("\\\\", "\\"), cbxOrig="56", gpuHours=G["hours"], gpuCost=G["cost"])
(P / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in OLD.items()) + "\\makeatletter\\newcommand{\\N}[1]{\\@ifundefined{n@#1}{\\PackageError{numbers}{no value for #1}{}\\textbf{??}}{\\@nameuse{n@#1}}}\n"
    + "\n".join(f"\\@namedef{{n@{k}}}{{{str(v).replace('-', '$-$') if str(v).startswith('-') else v}}}" for k, v in N.items()) + "\n\\makeatother\n"); json.dump(N, open(RD / "numbers.json", "w"), indent=0); print(len(N), "numbers")
