"""Checks the fast bootstrap in stats.py against direct re-indexing. usage: test_stats.py"""
import numpy as np, stats as S
g = np.random.default_rng(0); spk = np.array(["10", "9", "7", "7b"] * 5 + ["9"] * 3); n = len(spk); b = S.Boot(spk, 50, 1)
pos = np.round(g.normal(1, 1, (3, n)), 1); neg = np.round(g.normal(0, 1, n), 1); x = g.normal(0, 1, (6, n)) + g.normal(0, 1, (6, 1))
def comp(x):
    m = x.shape[1]; cm = x.mean(1, keepdims=True); sm = x.mean(0, keepdims=True); a = m * ((cm - x.mean()) ** 2).sum() / (len(x) - 1)
    return np.sqrt(max(0, (a - ((x - cm - sm + x.mean()) ** 2).sum() / ((len(x) - 1) * (m - 1))) / m))
A, C, M = b.auc(pos, neg), b.chain_sd(x), b.mean(x)
for d in range(51):
    ix = np.concatenate([np.flatnonzero(b.inv == s) for s in range(4) for _ in range(int(b.w[d, s]))])
    assert abs(A[d] - S.auc(pos[:, ix].ravel(), neg[ix])) < 1e-9 and abs(C[d] - comp(x[:, ix])) < 1e-9 and np.allclose(M[d], x[:, ix].mean(1))
assert abs(S.eer(np.array([1., 2, 3]), np.array([-1., 0, .5]))) < 1e-9
print("ok: AUC, chain SD and means match direct re-indexing on 51 draws")
