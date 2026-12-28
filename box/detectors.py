"""Pretrained detectors. score = higher means MORE SYNTHETIC. All see the same centred 4.04 s window (64,600 samples)."""
import sys, pathlib, torch, numpy as np, torch.nn as nn, torch.nn.functional as F, json
import os
M = pathlib.Path(os.environ.get("SVD_MODELS", str(pathlib.Path(__file__).resolve().parents[1] / "cache/models"))); N = 64600
def window(x):
    x = np.asarray(x, dtype=np.float32)
    if len(x) < N: x = np.tile(x, N // len(x) + 1)
    s = (len(x) - N) // 2; return x[s:s + N]
class W2V(nn.Module):
    """fairseq wav2vec 2.0 inference graph re-expressed with torchaudio; strict weight mapping, FC on mean pooled frames."""
    def __init__(s, name):
        super().__init__()
        from safetensors.torch import load_file
        from torchaudio.models import wav2vec2_model
        sd = load_file(str(M / name / "model.safetensors")); P = "m_ssl.model."
        d = sd["proj_fc.weight"].shape[1]; ff = sd[P + "encoder.layers.0.fc1.weight"].shape[0]
        L = 1 + max(int(k.split("encoder.layers.")[1].split(".")[0]) for k in sd if "encoder.layers." in k); big = L > 12   # small = post-norm, all others = pre-norm
        s.net = wav2vec2_model(extractor_mode="layer_norm" if big else "group_norm", extractor_conv_layer_config=None, extractor_conv_bias=big,
            encoder_embed_dim=d, encoder_projection_dropout=0., encoder_pos_conv_kernel=128, encoder_pos_conv_groups=16,
            encoder_num_layers=L, encoder_num_heads=16 if big else 12, encoder_attention_dropout=0.,
            encoder_ff_interm_features=ff, encoder_ff_interm_dropout=0., encoder_dropout=0.,
            encoder_layer_norm_first=big, encoder_layer_drop=0., aux_num_out=None)
        from torchaudio.models.wav2vec2.utils.import_fairseq import _convert_state_dict
        ssl = {k[len(P):]: v for k, v in sd.items() if k.startswith(P)}
        ssl = {k: v for k, v in ssl.items() if not k.startswith(("quantizer", "project_q", "final_proj", "mask_emb"))}
        s.net.load_state_dict(_convert_state_dict(ssl), strict=True)
        s.fc = nn.Linear(d, 2); s.fc.load_state_dict({"weight": sd["proj_fc.weight"], "bias": sd["proj_fc.bias"]})
    def forward(s, x):
        x = torch.stack([F.layer_norm(v, v.shape) for v in x]); e = s.net(x)[0].mean(1); z = s.fc(e); return z[:, 0] - z[:, 1], e
class AASIST(nn.Module):
    def __init__(s):
        super().__init__(); sys.path.insert(0, str(M / "aasist"))
        import AASIST as A
        s.m = A.Model(json.load(open(M / "aasist/AASIST.conf"))["model_config"]); s.m.load_state_dict(torch.load(M / "aasist/AASIST.pth", map_location="cpu", weights_only=True))
    def forward(s, x): e, z = s.m(x); return z[:, 0] - z[:, 1], e
class XLSR(nn.Module):
    """Generic self-supervised features (never trained on spoofing): frozen XLS-R-300M, mean-pooled mid and final layers."""
    def __init__(s):
        super().__init__()
        from transformers import Wav2Vec2Model
        s.m = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m")
    def forward(s, x):
        x = torch.stack([F.layer_norm(v, v.shape) for v in x]); h = s.m(x, output_hidden_states=True).hidden_states
        return x.new_zeros(len(x)), torch.cat([h[k].mean(1) for k in (6, 12, 24)], 1)
_P = {"w2vS": "wav2vec-small", "w2vL": "wav2vec-large", "mms300": "mms-300m", "mms1b": "mms-1b", "xlsr1b": "xls-r-1b", "xlsr2b": "xls-r-2b"}
NAMES = {"aasist": None, "xlsr300-frozen": None}
for k, v in _P.items(): NAMES[k + "-da"] = v + "-anti-deepfake"; NAMES[k + "-nda"] = v + "-anti-deepfake-nda"
def load(k): return (AASIST() if k == "aasist" else XLSR() if k == "xlsr300-frozen" else W2V(NAMES[k])).eval()
