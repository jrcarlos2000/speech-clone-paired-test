"""Pretrained detectors. score = higher means MORE SYNTHETIC. All see the same centred 4.04 s window (64,600 samples)."""
import sys, pathlib, torch, numpy as np, torch.nn as nn, torch.nn.functional as F, json
R = pathlib.Path(__file__).resolve().parents[1]; M = R / "cache/models"; N = 64600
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
        sd = load_file(str(M / name / "model.safetensors")); big = "mms" in name
        s.net = wav2vec2_model(extractor_mode="layer_norm" if big else "group_norm", extractor_conv_layer_config=None, extractor_conv_bias=big,
            encoder_embed_dim=1024 if big else 768, encoder_projection_dropout=0., encoder_pos_conv_kernel=128, encoder_pos_conv_groups=16,
            encoder_num_layers=24 if big else 12, encoder_num_heads=16 if big else 12, encoder_attention_dropout=0.,
            encoder_ff_interm_features=4096 if big else 3072, encoder_ff_interm_dropout=0., encoder_dropout=0.,
            encoder_layer_norm_first=big, encoder_layer_drop=0., aux_num_out=None)
        from torchaudio.models.wav2vec2.utils.import_fairseq import _convert_state_dict
        P = "m_ssl.model."; ssl = {k[len(P):]: v for k, v in sd.items() if k.startswith(P)}
        ssl = {k: v for k, v in ssl.items() if not k.startswith(("quantizer", "project_q", "final_proj", "mask_emb"))}
        s.net.load_state_dict(_convert_state_dict(ssl), strict=True)
        d = 1024 if big else 768; s.fc = nn.Linear(d, 2); s.fc.load_state_dict({"weight": sd["proj_fc.weight"], "bias": sd["proj_fc.bias"]})
    def forward(s, x):
        x = torch.stack([F.layer_norm(v, v.shape) for v in x]); e = s.net(x)[0].mean(1); z = s.fc(e); return z[:, 0] - z[:, 1], e
class AASIST(nn.Module):
    def __init__(s):
        super().__init__(); sys.path.insert(0, str(M / "aasist"))
        import AASIST as A
        s.m = A.Model(json.load(open(M / "aasist/AASIST.conf"))["model_config"]); s.m.load_state_dict(torch.load(M / "aasist/AASIST.pth", map_location="cpu", weights_only=True))
    def forward(s, x): e, z = s.m(x); return z[:, 0] - z[:, 1], e
NAMES = {"aasist": None, "w2v-da": "wav2vec-small-anti-deepfake", "w2v-nda": "wav2vec-small-anti-deepfake-nda",
         "mms-da": "mms-300m-anti-deepfake", "mms-nda": "mms-300m-anti-deepfake-nda"}
def load(k): return (AASIST() if k == "aasist" else W2V(NAMES[k])).eval()
