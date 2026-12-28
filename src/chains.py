"""Recording chains. Every chain is applied identically to genuine and cloned audio.
Order for every clip: level -> chain -> level. 'level' = mono 16 kHz, edge-silence trim, -23 dBFS RMS,
so that rate, padding and loudness cannot separate the classes."""
import subprocess, tempfile, os, hashlib, numpy as np, librosa, soundfile as sf
from scipy.signal import fftconvolve
SR = 16000
def rng_for(uid, chain): return np.random.default_rng(int(hashlib.sha256(f"{uid}|{chain}".encode()).hexdigest()[:12], 16))
def rms_norm(x, db=-23.0):
    x = x - x.mean(); x = x * (10 ** (db / 20) / (np.sqrt((x ** 2).mean()) + 1e-9))
    p = np.abs(x).max(); return x / p * 0.99 if p > 0.99 else x
def level(x, sr):
    if sr != SR: x = librosa.resample(x, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    _, (a, b) = librosa.effects.trim(x, top_db=40, frame_length=512, hop_length=128)
    return rms_norm(x[a:b]).astype(np.float32)
def ff(x, sr_in, enc, ext, sr_out=SR, af=None):
    with tempfile.TemporaryDirectory() as d:
        i, m, o = f"{d}/i.wav", f"{d}/m.{ext}", f"{d}/o.wav"
        sf.write(i, x, sr_in, subtype="PCM_16")
        q = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-threads", "1"]
        subprocess.run(q + ["-i", i] + (["-af", af] if af else []) + enc + [m], check=True)
        subprocess.run(q + ["-i", m, "-ar", str(sr_out), "-ac", "1", "-c:a", "pcm_s16le", o], check=True)
        return sf.read(o, dtype="float32")[0]
def c_clean(x, uid): return x
def c_pipeline(x, uid):
    r = rng_for(uid, "pipeline"); at = r.uniform(.92, 1.07); h = r.integers(2800, 3301); t = r.uniform(.6, .85)
    return ff(x, SR, ["-ar", "44100", "-c:a", "pcm_s16le"], "wav",
              af=f"aresample=44100,atempo={at:.3f},loudnorm=I=-18:TP=-2:LRA=11,adelay={h}:all=1,apad=pad_dur={t:.2f}")
def c_mp3(x, uid): return ff(x, SR, ["-c:a", "libmp3lame", "-b:a", "32k"], "mp3")
def c_opus(x, uid): return ff(x, SR, ["-c:a", "libopus", "-b:a", "16k", "-application", "voip"], "ogg")
def c_phone(x, uid): return ff(x, SR, ["-ar", "8000", "-c:a", "pcm_mulaw"], "wav", af="highpass=f=300,lowpass=f=3400")
def c_room(x, uid):
    r = rng_for(uid, "room"); rt = r.uniform(.25, .6); n = int(rt * SR); t = np.arange(n) / SR
    h = r.standard_normal(n) * np.exp(-6.9 * t / rt); h[: int(.002 * SR)] = 0; h *= 10 ** (-r.uniform(3, 9) / 20) / np.sqrt((h ** 2).sum()); h[0] = 1
    y = fftconvolve(x, h)[: len(x)]
    w = np.fft.rfft(r.standard_normal(len(y))); f = np.maximum(np.arange(len(w)), 1); nz = np.fft.irfft(w / np.sqrt(f), len(y))
    snr = r.uniform(15, 25); return y + nz * np.sqrt((y ** 2).mean() / (nz ** 2).mean() / 10 ** (snr / 10))
CHAINS = dict(clean=c_clean, pipeline=c_pipeline, mp3=c_mp3, opus=c_opus, phone=c_phone, room=c_room)
# 'encodec' (neural codec) and 'perth' (watermark) are batch stages: see render.py / perth_stage.py
def finish(y): return level(np.asarray(y, dtype=np.float32), SR)
