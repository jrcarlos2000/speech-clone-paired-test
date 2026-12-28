"""Word-level transcripts of the unscripted EARS recordings. usage: transcribe.py <ears dir> <model> <threads> [shard/shards] [limit]"""
import sys, json, pathlib, time, soundfile as sf
from faster_whisper import WhisperModel
O = pathlib.Path(sys.argv[1]); M = sys.argv[2]; k, n = map(int, (sys.argv[4] if len(sys.argv) > 4 else "0/1").split("/")); lim = int(sys.argv[5]) if len(sys.argv) > 5 else 999
F = [f for i in range(1, 108) for f in sorted((O / f"p{i:03d}").glob("freeform_*.flac"))][k::n][:lim]; m = WhisperModel(M, device="cpu", compute_type="int8", cpu_threads=int(sys.argv[3])); t = time.time(); a = 0
for f in F:
    o = f.with_suffix(".json")
    if o.exists(): continue
    s, i = m.transcribe(str(f), language="en", beam_size=1, word_timestamps=True, condition_on_previous_text=False, vad_filter=False); W = [[w.start, w.end, w.word, round(w.probability, 3)] for g in s for w in g.words]
    a += i.duration; o.write_text(json.dumps(W)); print(f.parent.name, f.stem, len(W), "words", round(a / (time.time() - t), 1), "x real time", flush=True)
print("TRANSCRIBED", len(F), flush=True)
