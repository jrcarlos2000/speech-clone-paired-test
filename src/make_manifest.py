"""Paired manifest. Per speaker: 1 reference recording (8-15 s) and 6 target sentences (5-11 s), disjoint, seed 42."""
import csv, random, pathlib, soundfile as sf
R = pathlib.Path(__file__).resolve().parents[1]; L = R / "cache/librispeech/LibriSpeech"
SPLIT = {"dev-clean": "dev", "dev-other": "dev", "test-clean": "test", "test-other": "test"}
sex = {l.split("|")[0].strip(): l.split("|")[1].strip() for l in open(L / "SPEAKERS.TXT") if not l.startswith(";")}
rows = []
for sub, split in SPLIT.items():
    for spk in sorted((L / sub).iterdir(), key=lambda p: int(p.name)):
        utts = []
        for t in sorted(spk.glob("*/*.trans.txt")):
            for line in open(t):
                uid, txt = line.strip().split(" ", 1); f = t.parent / f"{uid}.flac"
                utts.append((uid, txt, f, sf.info(str(f)).duration))
        random.Random(f"42-{spk.name}").shuffle(utts)
        # Prefer one chapter for reference and targets, so a clone's reference shares the genuine target's microphone and room.
        ch = {}; [ch.setdefault(u[0].split("-")[1], []).append(u) for u in utts]
        best = max(sorted(ch), key=lambda c: min(6, sum(5 <= u[3] <= 11 for u in ch[c]) - 1) + 10 * any(8 <= u[3] <= 15 for u in ch[c]))
        order = ch[best] + [u for u in utts if u[0].split("-")[1] != best]
        ref = next((u for u in ch[best] if 11 < u[3] <= 15), None) or next(u for u in order if 8 <= u[3] <= 15)
        tg = [u for u in order if u is not ref and 5 <= u[3] <= 11][:6]; assert len(tg) == 6, spk.name
        for role, us in (("ref", [ref]), ("target", tg)):
            for u in us:
                rows.append(dict(split=split, subset=sub, speaker=spk.name, sex=sex[spk.name], role=role, uid=u[0], same_chapter=int(u[0].split('-')[1] == ref[0].split('-')[1]),
                                 dur=round(u[3], 3), text=u[1].capitalize() + ".", path=str(u[2].relative_to(R))))
with open(R / "manifest.csv", "w") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
for s in ("dev", "test"):
    x = [r for r in rows if r["split"] == s and r["role"] == "target"]
    print(s, len({r["speaker"] for r in x}), "speakers", len(x), "targets", round(sum(r["dur"] for r in x) / 60, 1), "min")
