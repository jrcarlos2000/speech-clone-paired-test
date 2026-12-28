"""EARS has strong rumble below the voice (about 45 dB above the level of its pauses in the speech band). A clone would not have it, so it would give the class away.
Every version of every EARS sentence, genuine or cloned, gets the same high-pass at 80 Hz before anything else; so does the reference the clones are made from."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
def highpass(x, sr): return sosfiltfilt(butter(4, 80, "highpass", fs=sr, output="sos"), x).astype(np.float32)
