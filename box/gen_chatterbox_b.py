"""Batched Chatterbox decoding. Same embeddings, guidance, penalties and sampler as chatterbox.tts.generate; rows are left-padded and
masked, with explicit rotary positions, so they do not interact. Refuses to run unless teacher-forced logits match the original loop."""
import torch, numpy as np, time, sys
from common import *
from chatterbox.tts import ChatterboxTTS, punc_norm, drop_invalid_tokens
from transformers.generation.logits_process import MinPLogitsWarper, RepetitionPenaltyLogitsProcessor
import torch.nn.functional as F
m = ChatterboxTTS.from_pretrained("cuda"); t3 = m.t3; hp = t3.hp; CFG, TEMP = .5, .8; minp = MinPLogitsWarper(min_p=.05); rep = RepetitionPenaltyLogitsProcessor(penalty=1.2)
class Off:
    def apply_watermark(self, w, sample_rate): return np.asarray(w)
m.watermarker = Off()
def text(t):
    x = m.tokenizer.text_to_tokens(punc_norm(t)).to("cuda"); x = torch.cat([x, x]); return F.pad(F.pad(x, (1, 0), value=hp.start_text_token), (0, 1), value=hp.stop_text_token).long()
@torch.inference_mode()
def prefix(conds, t):                                             # exactly the original's inputs_embeds, 2 rows (cond, uncond)
    x = text(t); e, _ = t3.prepare_input_embeds(t3_cond=conds.t3, text_tokens=x, speech_tokens=hp.start_speech_token * torch.ones_like(x[:, :1]), cfg_weight=CFG)
    b = t3.speech_emb(torch.tensor([[hp.start_speech_token]], device="cuda")) + t3.speech_pos_emb.get_fixed_embedding(0); return torch.cat([e, torch.cat([b, b])], 1)
@torch.inference_mode()
def decode(P, forced=None, seed=0, max_new=1000):
    K = len(P); L = max(p.shape[1] for p in P); g = torch.Generator("cuda").manual_seed(seed)
    E = torch.cat([F.pad(p, (0, 0, L - p.shape[1], 0)) for p in P]); M = torch.cat([F.pad(torch.ones(2, p.shape[1], device="cuda", dtype=torch.long), (L - p.shape[1], 0)) for p in P])
    pos = (M.cumsum(1) - 1).clamp(min=0); o = t3.tfmr(inputs_embeds=E, attention_mask=M, position_ids=pos, use_cache=True); past = o.past_key_values; h = o.last_hidden_state[:, -1]
    ids = torch.full((K, 1), hp.start_speech_token, device="cuda"); done = torch.zeros(K, dtype=torch.bool, device="cuda"); last = pos[:, -1:]; LG = []
    for i in range(max_new if forced is None else forced.shape[1]):
        z = t3.speech_head(h); c, u = z[0::2], z[1::2]; z = c + CFG * (c - u)
        if forced is not None: LG.append(z.clone()); nx = forced[:, i:i + 1]
        else: z = rep(ids, z) / TEMP; nx = torch.multinomial(torch.softmax(minp(ids, z), -1), 1, generator=g)
        ids = torch.cat([ids, nx], 1); done |= nx[:, 0] == hp.stop_speech_token
        if forced is None and i % 8 == 7 and done.all(): break
        e = (t3.speech_emb(nx) + t3.speech_pos_emb.get_fixed_embedding(i + 1)).repeat_interleave(2, 0); M = torch.cat([M, M.new_ones(2 * K, 1)], 1); last = last + 1
        o = t3.tfmr(inputs_embeds=e, attention_mask=M, position_ids=last, past_key_values=past, use_cache=True); past = o.past_key_values; h = o.last_hidden_state[:, -1]
    return (torch.stack(LG, 1) if forced is not None else ids[:, 1:])
def cond(s): m.prepare_conditionals(str(ROOT / "refs" / f"{s}.wav"), exaggeration=.5); return m.conds
# --- equivalence check against the unmodified loop: record its logits, replay its tokens in a padded batch
rows = [TG[i] for i in (0, 7, 200, 460)]; P, TK, OL = [], [], []; cap = []; hk = t3.speech_head.register_forward_hook(lambda _m, _i, o: cap.append(o[:, -1].detach()))
for r in rows:
    c = cond(r["speaker"]); cap.clear(); torch.manual_seed(seed(r["uid"]))
    with torch.inference_mode(): tk = t3.inference(t3_cond=c.t3, text_tokens=text(r["text"]), max_new_tokens=120, temperature=TEMP, cfg_weight=CFG, repetition_penalty=1.2, min_p=.05, top_p=1.)
    OL.append(torch.stack([q[0] + CFG * (q[0] - q[1]) for q in cap[: tk.shape[1]]])); TK.append(tk[0]); P.append(prefix(c, r["text"]))
hk.remove(); n = min(len(t) for t in TK); Z = decode(P, forced=torch.stack([t[:n] for t in TK]))
d = max((Z[k, :n] - OL[k][:n]).abs().max().item() for k in range(4)); sc = OL[0].std().item(); agree = np.mean([(Z[k, :n].argmax(-1) == OL[k][:n].argmax(-1)).float().mean().item() for k in range(4)])
pd = max((torch.softmax(Z[k, :n] / TEMP, -1) - torch.softmax(OL[k][:n] / TEMP, -1)).abs().max().item() for k in range(4))
print(f"EQUIV steps={n} max|dlogit|={d:.5f} (logit sd {sc:.2f}) argmax agreement={agree:.4f} max|dprob|={pd:.5f}", flush=True)
if not (agree > .99 and pd < .02): sys.exit("EQUIV_FAIL")
# --- generation
B = int(os.environ.get("B", "24")); t0 = time.time(); n = 0; todo = [r for r in TG if claim("chatterbox", r["uid"])]
for i in range(0, len(todo), B):
    b = todo[i:i + B]; C = {}
    for r in b:
        if r["speaker"] not in C: C[r["speaker"]] = cond(r["speaker"])
    T = decode([prefix(C[r["speaker"]], r["text"]) for r in b], seed=seed(b[0]["uid"]))
    for r, t in zip(b, T):
        e = (t == hp.stop_speech_token).nonzero(); t = t[: e[0, 0] + 1] if len(e) else t
        with torch.inference_mode(): t = drop_invalid_tokens(t); w, _ = m.s3gen.inference(speech_tokens=t[t < 6561].to("cuda"), ref_dict=C[r["speaker"]].gen)
        save("chatterbox", r["uid"], w.squeeze(0).cpu().numpy(), m.sr); n += 1
    print("cbx", n, "/", len(todo), round((time.time() - t0) / n, 2), "s/clip", flush=True)
print("CBX_DONE", n, flush=True)
