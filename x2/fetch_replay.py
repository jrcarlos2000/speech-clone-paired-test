"""ReplayDF, English part: every clip was really played through a loudspeaker and recorded again. Each file is levelled and cut to the central 4.04 s window like every other clip,
and only the window is kept. Also fetches the measured loudspeaker-room-microphone impulse response of each setup.
usage: python fetch_replay.py <meta.json> <out dir>   writes <out>/replay.npy (int16 [n, 64600], rows as in <out>/rows.json), <out>/ir/<setup>.wav"""
import io, sys, json, pathlib, time, urllib.request, os, concurrent.futures as cf, numpy as np, soundfile as sf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "box")); import chains as C
os.environ["OMP_NUM_THREADS"] = "1"; B = "https://huggingface.co/datasets/mueller91/ReplayDF/resolve/main/"; N = 64600
def get(p):
    for a in range(12):
        try: return urllib.request.urlopen(B + p, timeout=60).read()
        except Exception as e: err = e; time.sleep(min(60, 4 * (a + 1)))
    raise err
def window(x): x = np.tile(x, N // len(x) + 1) if len(x) < N else x; s = (len(x) - N) // 2; return x[s:s + N]
def job(p):
    x, sr = sf.read(io.BytesIO(get(p)), dtype="float32", always_2d=True); y = C.level(x.mean(1), sr); return (np.clip(window(y), -1, 1) * 32767).astype(np.int16), len(y) / C.SR
if __name__ == "__main__":
    R = [r for r in json.load(open(sys.argv[1])) if r["language"] == "en"]; R.sort(key=lambda r: r["recorded_file"]); O = pathlib.Path(sys.argv[2]); (O / "ir").mkdir(parents=True, exist_ok=True)
    for u in sorted({r["uid"] for r in R}):
        f = O / "ir" / f"{u}.wav"
        if not f.exists(): f.write_bytes(get(f"aux/{u}/RIR.wav"))
    print("impulse responses", len(list((O / "ir").glob("*.wav"))), flush=True)
    A = np.lib.format.open_memmap(O / "part.npy", "r+" if (O / "part.npy").exists() else "w+", np.int16, (len(R), N)); st = O / "done.json"; done = json.load(open(st)) if st.exists() else {}
    with cf.ThreadPoolExecutor(10) as ex:
        F = {ex.submit(job, r["recorded_file"]): i for i, r in enumerate(R) if str(i) not in done}; t = time.time()
        for n, f in enumerate(cf.as_completed(F)):
            try: A[F[f]], done[str(F[f])] = f.result()
            except Exception as e: print("FAIL", R[F[f]]["recorded_file"], repr(e), flush=True)
            if n % 400 == 399: A.flush(); json.dump(done, open(st, "w")); print(len(done), "/", len(R), round(time.time() - t), "s", flush=True)
    A.flush(); json.dump(done, open(st, "w")); json.dump([dict(r, dur=done.get(str(i))) for i, r in enumerate(R)], open(O / "rows.json", "w"))
    if len(done) == len(R): os.rename(O / "part.npy", O / "replay.npy")
    print("REPLAY_DONE", len(done), "/", len(R), flush=True)
