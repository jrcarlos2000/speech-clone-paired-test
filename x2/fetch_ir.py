"""Only the 109 ReplayDF impulse responses that x2/analysis.py needs (48 MB, licence: see LICENSE-DATA.md). usage, from the study folder: python x2/fetch_ir.py"""
import json, os, pathlib, time, urllib.request, concurrent.futures as cf
O = pathlib.Path("cache/x2/replay/ir"); O.mkdir(parents=True, exist_ok=True); B = "https://huggingface.co/datasets/mueller91/ReplayDF/resolve/7e9b4124410455ec7837d69ded6fc8e8eda95292/aux/"
def get(u):
    f = O / f"{u}.wav"
    for a in range(8):
        if f.exists(): return
        try: b = urllib.request.urlopen(f"{B}{u}/RIR.wav", timeout=60).read(); f.with_suffix(".part").write_bytes(b); os.replace(f.with_suffix(".part"), f)
        except Exception as e: err = e; time.sleep(2 * (a + 1))
    if not f.exists(): raise err
with cf.ThreadPoolExecutor(8) as ex: list(ex.map(get, sorted({r["uid"] for r in json.load(open("cache/x2/replay/rows.json"))})))
R = pathlib.Path("cache/x2/root"); R.mkdir(exist_ok=True); (R / "ir").exists() or (R / "ir").symlink_to("../replay/ir"); print(len(list(O.glob("*.wav"))), "impulse responses")
