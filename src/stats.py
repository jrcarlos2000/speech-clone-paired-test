"""Rank statistics and a fast speaker bootstrap. Scores: higher = more synthetic.

Every quantity we bootstrap is a function of sums over speakers, so one matrix of speaker counts
(draws x speakers) replaces re-indexing the clips 10,000 times. test_stats.py checks this against the direct way."""
import numpy as np
from scipy.stats import rankdata


def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg])); n, m = len(pos), len(neg)
    return (r[:n].sum() - n * (n + 1) / 2) / (n * m)


def eer(pos, neg):
    t = np.sort(np.concatenate([pos, neg]))
    miss = np.searchsorted(np.sort(pos), t, "left") / len(pos); fa = 1 - np.searchsorted(np.sort(neg), t, "left") / len(neg)
    i = np.argmin(np.abs(miss - fa)); return (miss[i] + fa[i]) / 2


def ci(d, a=.05):
    return np.percentile(d, [100 * a / 2, 100 * (1 - a / 2)], axis=0)


def pval(d):
    """Two-sided bootstrap p: twice the smaller tail beyond zero, never below 2/(draws+1)."""
    d = np.asarray(d); return float(min(1, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)))


class Boot:
    """Speaker bootstrap for one split. w[d, s] = how often speaker s was drawn in draw d."""
    def __init__(s, speakers, draws, seed):
        s.names, s.inv = np.unique(speakers, return_inverse=True); k = len(s.names); g = np.random.default_rng(seed)
        s.w = np.stack([np.bincount(g.integers(0, k, k), minlength=k) for _ in range(draws)]).astype(np.float64)
        s.w = np.vstack([np.ones(k), s.w])                      # row 0 is the point estimate
        s.n = np.bincount(s.inv, minlength=k).astype(float)     # sentences per speaker

    def sums(s, x):
        """x: [..., sentence] -> [..., speaker] sums."""
        o = np.zeros(x.shape[:-1] + (len(s.n),)); np.add.at(np.moveaxis(o, -1, 0), s.inv, np.moveaxis(x, -1, 0)); return o

    def mean(s, x):
        """[..., sentence] -> [draw, ...] means."""
        return np.moveaxis(s.sums(x) @ s.w.T, -1, 0) / (s.w @ s.n).reshape((-1,) + (1,) * (x.ndim - 1))

    def auc(s, pos, neg):
        """pos: [m, sentence] (m clone versions pooled), neg: [sentence]. Returns [draw]."""
        k = len(s.n); o = np.argsort(neg, kind="stable"); sn = neg[o]; si = s.inv[o]
        c = np.vstack([np.zeros(k), np.cumsum(np.eye(k)[si], 0)])                       # negatives of each speaker below a rank
        p = pos.reshape(-1); below = (c[np.searchsorted(sn, p, "left")] + c[np.searchsorted(sn, p, "right")]) / 2
        U = np.zeros((k, k)); np.add.at(U, np.tile(s.inv, pos.shape[0]), below); n = s.w @ s.n
        return np.einsum("ds,st,dt->d", s.w, U, s.w, optimize=True) / (pos.shape[0] * n * n)

    def chain_sd(s, x):
        """x: [chain, sentence]. SD of chain means over the same sentences: unbiased variance component. Returns [draw]."""
        K = len(x); n = s.w @ s.n; cm = s.mean(x); gm = cm.mean(1)
        q = s.w @ s.sums((x ** 2).sum(0)); sq = s.w @ s.sums(x.mean(0) ** 2)
        ms_chain = n * ((cm - gm[:, None]) ** 2).sum(1) / (K - 1)
        ms_res = (q - n * (cm ** 2).sum(1) - K * sq + n * K * gm ** 2) / ((K - 1) * (n - 1))
        return np.sqrt(np.maximum(0, (ms_chain - ms_res) / n))
