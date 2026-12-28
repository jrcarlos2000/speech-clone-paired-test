import csv, os, pathlib, time
ROOT = pathlib.Path(os.environ.get("SVD", str(pathlib.Path.home() / "svd")))
ALL = list(csv.DictReader(open(ROOT / "manifest.csv")))
REF = {r["speaker"]: r for r in ALL if r["role"] == "ref"}
TG = [r for r in ALL if r["role"] == "target"]
TG.sort(key=lambda r: (r["split"], int(r["speaker"]), r["uid"]))
def seed(uid): return int(uid.replace("-", "")) % 2**31
def claim(sysname, uid):
    """Lock-file work queue, so any number of workers can share one list. True if this worker owns the clip."""
    d = ROOT / "clones" / sysname; d.mkdir(parents=True, exist_ok=True)
    if (d / f"{uid}.wav").exists(): return False
    try: os.close(os.open(d / f"{uid}.lock", os.O_CREAT | os.O_EXCL)); return True
    except FileExistsError: return False
def save(sysname, uid, w, sr):
    import soundfile as sf
    f = ROOT / "clones" / sysname / f"{uid}.wav"; t = str(f)[:-4] + ".tmp.wav"
    sf.write(t, w, sr, subtype="PCM_16"); os.rename(t, f)
