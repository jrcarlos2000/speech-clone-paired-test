"""Speakers with fewer than four short read passages get their shortest ones instead. usage: python fetch_read.py <ears dir>"""
import sys, io, zipfile, pathlib, concurrent.futures as cf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); from fetch_ears import Remote, BASE, grab
O = pathlib.Path(sys.argv[1])
def more(p):
    d = O / p
    if len(list(d.glob("*_regular.flac"))) >= 4: return p, 0
    z = zipfile.ZipFile(io.BufferedReader(Remote(BASE + p + ".zip"), 1 << 21)); I = {n.split("/")[-1]: (n, z.getinfo(n).file_size) for n in z.namelist() if n.endswith("_regular.wav") and n.split("/")[-1].startswith(("rainbow", "sentences"))}
    for n in sorted(I, key=lambda n: I[n][1])[:6]: grab(z, I[n][0], d / n.replace(".wav", ".flac"))
    return p, len(I)
with cf.ThreadPoolExecutor(5) as ex: print([r for r in ex.map(more, [f"p{i:03d}" for i in range(1, 108)]) if r[1]])
