"""Hand-made signal features on the 4.04 s window: 20 LFCC means + stds, plus the original scaffold's scalar features."""
import numpy as np
from scipy.fftpack import dct
N, H = 512, 160; W = np.hanning(N); FR = np.fft.rfftfreq(N, 1 / 16000)
E = np.linspace(0, 8000, 42); FB = np.maximum(0, np.minimum((FR[None] - E[:-2, None]) / (E[1:-1] - E[:-2])[:, None], (E[2:, None] - FR[None]) / (E[2:] - E[1:-1])[:, None]))
def feats(x):
    S = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, N)[::H] * W, axis=1)) ** 2 + 1e-10
    c = dct(np.log(S @ FB.T + 1e-10), axis=1, norm="ortho")[:, :20]; p = S.mean(0); p = p / p.sum(); cs = np.cumsum(p)
    e = np.log10(S.sum(1)); env = np.sqrt((x[: len(x) // 80 * 80].reshape(-1, 80) ** 2).mean(1)); m = np.abs(np.fft.rfft(env - env.mean())); mf = np.fft.rfftfreq(len(env), 80 / 16000)
    ex = [p[FR >= 7000].sum(), p[FR >= 4000].sum(), (FR * p).sum(), FR[np.searchsorted(cs, .95)], np.exp(np.log(p + 1e-12).mean()) / p.mean(),
          ((x[:-1] * x[1:]) < 0).mean(), e.std(), np.percentile(e, 5) - np.percentile(e, 95), m[(mf >= 2) & (mf < 8)].sum() / (m[mf < 50].sum() + 1e-9),
          np.abs(x).max() / (np.sqrt((x ** 2).mean()) + 1e-9)]
    return np.concatenate([c.mean(0), c.std(0), ex]).astype(np.float32)
