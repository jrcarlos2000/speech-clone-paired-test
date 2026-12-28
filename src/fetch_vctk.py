"""VCTK control (studio, 48 kHz, never MP3): 40 speakers x (reference of ~10 s from 2-4 recordings + 4 longest other sentences). Appends to manifest."""
import json, urllib.request as U, io, csv, pathlib, numpy as np, soundfile as sf, librosa, time
from concurrent.futures import ThreadPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; B = R / "cache/bundle"; API = "https://datasets-server.huggingface.co/rows?dataset=sanchit-gandhi/vctk&config=default&split=train&offset=%d&length=100"
def get(u, n=6):
    for k in range(n):
        try: return U.urlopen(U.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=40).read()
        except Exception as e: err = e; time.sleep(2 * (k + 1))
    raise err
def page(o): return [r["row"] for r in json.loads(get(API % o))["rows"]]
with ThreadPoolExecutor(6) as ex: P = list(ex.map(page, range(100, 88000, 1900)))
by = {}
for rows in P:
    for r in rows:
        if "mic2" in json.dumps({k: v for k, v in r.items() if k != "audio"}): continue
        by.setdefault(r["speaker_id"], {})[r["text_id"]] = r
print(len(by), "speakers seen; keys", [k for k in P[0][0] if k != "audio"])
def spk(s):
    rs = sorted(by[s].values(), key=lambda r: (-len(r["text"]), r["text_id"]))[:12]; A = []
    for r in rs:
        a, sr = sf.read(io.BytesIO(get(r["audio"][0]["src"])), dtype="float32"); a, _ = librosa.effects.trim(a if a.ndim == 1 else a[:, 0], top_db=35); A.append((r, a, sr))
    A.sort(key=lambda t: -len(t[1])); tg, rest = A[:4], A[4:]; ref, txt, sr = [], [], A[0][2]
    for r, a, _ in rest:
        if sum(map(len, ref)) / sr > 9: break
        ref += [a, np.zeros(int(.2 * sr), np.float32)]; txt.append(r["text"].strip())
    ref = np.concatenate(ref); sid = "9" + s.strip("ps").zfill(4)
    sf.write(str(B / "refs" / f"{sid}.wav"), librosa.resample(ref, orig_sr=sr, target_sr=24000, res_type="soxr_hq"), 24000, subtype="PCM_16")
    out = [dict(split="vctk", subset="vctk", speaker=sid, sex=tg[0][0].get("gender", "?")[:1], role="ref", uid=f"{sid}-0-0000", same_chapter=1, dur=round(len(ref) / sr, 3), text=" ".join(txt), path=s)]
    for r, a, _ in tg:
        uid = f"{sid}-1-{r['text_id']}"; sf.write(str(B / "genuine" / f"{uid}.flac"), a, sr, subtype="PCM_16")
        out.append(dict(split="vctk", subset="vctk", speaker=sid, sex=out[0]["sex"], role="target", uid=uid, same_chapter=1, dur=round(len(a) / sr, 3), text=r["text"].strip(), path=s))
    return out, sr
S = sorted(s for s in by if len(by[s]) >= 12 and s != "p315")[:40]
with ThreadPoolExecutor(8) as ex: O = list(ex.map(spk, S))
rows = [r for r in csv.DictReader(open(R / "manifest.csv")) if r["split"] != "vctk"] + [r for o, _ in O for r in o]
with open(R / "manifest.csv", "w") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
d = [r["dur"] for o, _ in O for r in o if r["role"] == "target"]; print(len(S), "speakers", len(d), "targets; sr", {s for _, s in O}, "dur min/median", min(d), np.median(d), "| refs", sorted(o[0]["dur"] for o, _ in O)[:3])
