# Adversarial Design Review: `study/PROTOCOL.md`

Most serious first.

## 1. Remaining confounds inflating Authenticity AUC
- **Mic/room vs. 24 kHz vocoder floor:** Beyond LibriSpeech's MP3 history, `dev-other`/`test-other` carry volunteer mics and room noise, while Chatterbox/F5-TTS/Qwen3 synthesize at 24 kHz with clean vocoder floors before 16 kHz downsampling. Even on `clean`, detectors separate ambient/MP3 floor from vocoder floor without hearing synthesis.
- **Levelling, 4.04 s crop, stochastic chains:** Pre/post `edge-silence trim` (including `pipeline`'s 3 s pad) triggers differently on real noise vs. TTS silence; centred 4.04 s crops couple with TTS vs. human rate/pauses. Unless `pipeline` (0.92–1.07 stretch) and `room` (15–25 dB SNR, reverb) lock identical random draws across all 4 versions of a sentence, stochasticity leaks across versions.
- **Ref-chapter & selection bias:** Protocol omits whether references are same- or cross-chapter vs. targets (chapter leakage vs. clone-only mic mismatch). Dropping sentences whenever *any* clone fails WER/duration prunes noisy `test-other` and hard prosody.
- **Pretraining exposure:** AntiDeepfake/SSL models likely saw LibriSpeech/LibriTTS genuine audio, inflating clean AUC.

## 2. Chain sensitivity (`|2 AUC - 1|`) is biased and incomplete
- **Folded-statistic bias:** `E[|2*AUC_hat - 1|] > |2*AUC - 1|` (>0 at null). Percentile bootstrap near 0 has invalid coverage and biases H3: noisier models look more chain-sensitive, while augmented models saturating genuine scores at the sigmoid floor look "invariant" via compression.
- **Genuine-only blind spot:** Fixing genuine misses `chain × authenticity` interaction—a detector can show `|2*AUC - 1| ≈ 0` on genuine while collapsing on clones under `opus`/`phone`.
- **Pooled vs. paired & lost sign:** Pooling across speakers lets speaker variance dilute chain AUC (penalizing calibrated models); use paired within-sentence `P(s_{i,A} > s_{i,B})`. Taking `|·|` hides direction (more-synthetic vs. more-genuine), separating FAR from misses.

## 3. H1–H3 and bootstrap flaws
- **H1 strawman + cherry-picked pair:** At `rho=1`, chain is a 100% dev shortcut; reversed-AUC drop vs. `rho=0.5` is textbook (arXiv 2306.00044), telling us nothing about pretrained detectors. Restricting AASIST (H1c) to one spectral-cutoff pair (`mp3`/`opus`) looks cherry-picked; bootstrapping only test speakers ignores seed variance.
- **H2 threshold uncertainty & shift vs. discrimination:** Fixing 5% FAR on 73 dev speakers treats a noisy quantile as exact (bootstrap dev+test jointly). Fixed-threshold FAR rises from calibratable score shift, and averaging 5 chains lets one harsh chain (`phone`/`pipeline`) drive H2.
- **H3 overclaims:** All 6 AntiDeepfake pairs share one augmentation recipe (speaker bootstrap cannot generalize to "augmentation"), and folded `|2*AUC - 1|` confounds saturation with invariance.

## 4. Hostile Interspeech rejection grounds
- **Incremental novelty (vs. 2306.00044, 2607.03150, 2612.07089):** Without a lossless genuine control and variance decomposition (chain vs. synthesis effect sizes), reviewers will view this as re-confirming known codec shortcuts on newer TTS.
- **Read-English MP3-tainted corpus + forced 4.04 s crop** (handicapping variable-length SSL models for AASIST).
- **Private study:** Multi-language refs + Malay FLEURS conflates language with channel and is non-reproducible; without matching estimands it reads as anecdotal.

## 5. Cheap additions while GPU is up
1. **Lossless control:** 20–30 VCTK speakers (48 kHz studio WAV, 4–6 sentences) neutralizes LibriSpeech-MP3 (~15 min GPU).
2. **Vocoder copy-synthesis:** Resynthesize genuine mels via one TTS vocoder (plus EnCodec on genuine/clones) to isolate vocoder floor from synthesis.
3. **Save raw logits + full-length SSL scores** alongside 4.04 s (avoids saturation; enables EER/minDCF).
4. **Zero-GPU upgrades:** Run chain sensitivity on **clones too**, add signed within-sentence Δ and two-way `R²` (authenticity, chain, interaction, speaker), and bootstrap dev threshold in H2.
5. **Paired RNG + H1c breadth:** Lock `room`/`pipeline` draws per sentence across all 4 versions, log ref-chapter match, and run H1c on 3 pairs (`mp3/opus`, `clean/room`, `clean/phone`).
