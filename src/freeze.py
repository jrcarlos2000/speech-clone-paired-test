"""Hash the protocol and analysis code. Run once, after the development analysis and before any test score is opened."""
import ast, hashlib, json, pathlib, sys, datetime, re
R = pathlib.Path(sys.argv[1]).resolve(); src = (R / "src/analysis.py").read_text(); files = ast.literal_eval(re.search(r"^FREEZE = (\[.*\])", src, re.M).group(1))
o = R / "results/freeze.json"; assert not o.exists(), "already frozen"
json.dump(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), sha256={p: hashlib.sha256((R / p).read_bytes()).hexdigest() for p in files}), open(o, "w"), indent=1); print(o.read_text())
