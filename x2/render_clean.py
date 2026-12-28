"""Windows of the first experiment's test sentences for the networks trained in train_rooms.py: clean (fixes a threshold), simulated room, MIT rooms. Also the list of development sentences kept in the first experiment.
usage: TEST_AUDIO=. SVD=<root with rirs/ and ir/> render_clean.py ears genuine <workers>    run from the study folder; the first two words only satisfy render.py's argument parsing"""
import os, sys, csv, json, numpy as np, soundfile as sf; from concurrent.futures import ProcessPoolExecutor
import render as D; C = D.C; SY = ("chatterbox", "f5", "qwen"); M = list(csv.DictReader(open("manifest.csv"))); K = lambda r: (int(r["speaker"]), r["uid"]); part = lambda s: sorted([r for r in M if r["role"] == "target" and r["split"] == s], key=K)
def job(a): c, r = a; x = C.level(*sf.read(r["path"] if c == "genuine" else f"cache/box/clones/{c}/{r['uid']}.wav", dtype="float32")); return [D.i16(x), D.i16(C.finish(C.CHAINS["room"](x, r["uid"]))), D.i16(C.finish(D.measured(x, r["uid"])))]
if __name__ == "__main__":
    Q = {(q["uid"], q["cls"]): q for q in map(json.loads, open("cache/box/qc.jsonl"))}; ok = lambda u: all(Q[u, c]["wer"] - Q[u, "genuine"]["wer"] <= .3 and .5 <= Q[u, c]["dur"] / Q[u, "genuine"]["dur"] <= 2 for c in SY)
    k = np.array([ok(r["uid"]) for r in part("dev")]); np.save(D.ROOT / "win/dev_keep.npy", k); print("kept", k.sum(), "of", len(k), flush=True); R = part("test")
    with ProcessPoolExecutor(int(sys.argv[3])) as ex:
        for c in ("genuine",) + SY:
            O = list(ex.map(job, [(c, r) for r in R], chunksize=4)); [np.save(D.ROOT / "win" / f"test__{c}__{n}.npy", np.stack([o[i] for o in O])) for i, n in enumerate(("clean", "room", "measured"))]; print(c, len(R), flush=True)
