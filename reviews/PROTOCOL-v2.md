# Protocol v2: does a clone detector hear the voice or the recording chain?

Written 2026-12-27 after an adversarial design review (`reviews/protocol-agy.md`) and before any controlled-study clone was
scored. v1 is kept in `reviews/`. The analysis code is developed on the development split, then this file and the code are
hashed into `results/freeze.json`. Test-split scores are produced by the same GPU batch job but are not copied from that
machine or opened until the hash exists.

## Data
- LibriSpeech. Development = dev-clean + dev-other (73 speakers). Test = test-clean + test-other (73 other speakers).
  Per speaker, seed 42: 1 reference (8-15 s) and 6 other sentences (5-11 s), from the same chapter as the reference wherever
  possible, so that the clone's reference shares the genuine sentence's microphone and room.
- VCTK control (never MP3-coded, studio, 48 kHz): 40 speakers x 4 sentences. Evaluation only.
- Four versions of every sentence: genuine, and zero-shot clones of the same speaker reading the same text from
  Chatterbox, F5-TTS v1 and Qwen3-TTS-1.7B-Base. Chatterbox's watermark is off at generation and studied as a chain.
- Exclusion: a sentence leaves in ALL versions if any clone's Whisper WER exceeds the genuine recording's WER by more than
  0.30, or its duration is outside 0.5-2.0 x genuine. Counts per subset are reported, with a no-exclusion sensitivity run.

## Chains
Identical processing of all four versions, on one machine with one ffmpeg build. Random draws are keyed to the sentence, so
all versions of a sentence get the same stretch, room and noise. Levelling (mono 16 kHz, edge trim, -23 dBFS) before and
after. Detectors see the same centred 4.04 s.
- Everyday (6): clean, pipeline, mp3 (32 kbps), opus (16 kbps), phone (mu-law, 8 kHz), room (reverberation + noise).
- Neural, exploratory (3): EnCodec 6 kbps, Vocos copy-synthesis, Perth watermark.

## Detectors (score = synthetic logit minus genuine logit)
- Pretrained: AASIST; AntiDeepfake x 6 backbones, each with and without augmentation.
- Trained here on development data: logistic regression on 50 signal features; logistic regression on frozen XLS-R-300M;
  AASIST fine-tuned; XLS-R-300M fine-tuned.

## Estimands
1. Voice effect V = mean over chains and systems of [mean clone score - mean genuine score], and the matching AUC.
2. Chain effect C = SD over the 6 everyday chains of the mean score of the SAME genuine sentences, using the unbiased
   variance component (chain mean square minus residual mean square, over n), floored at 0. Same for clones.
3. Chain-to-voice ratio CVR = C / V. 0: the detector ignores the chain. 1: a typical chain change moves the score as
   far as cloning the voice does. Unit-free, so detectors can be compared.
4. False alarms at a fixed threshold: 5% false alarms on clean development genuine speech, applied unchanged to every chain.
   Reported per chain, beside the AUC and the EER that a chain-specific threshold would give (shift vs lost discrimination).
5. Confounded training: genuine follows chain A and clones chain B for a share rho of training clips, the rest reversed. Test AUC with
   the allocation kept, and swapped. LR models: all 30 ordered pairs of everyday chains. Fine-tuned models: 3 pairs
   (mp3/opus, clean/room, clean/phone) x 3 seeds.

## Primary hypotheses (test split; two-sided; Holm over the six)
- H1a-d. For each of the four trained detectors, swapped-allocation AUC is lower after rho = 0.95 than after rho = 0.5: 5%
  counter-examples do not remove the shortcut. (rho = 1 is reported as a replication of Shim et al. 2023.)
- H2. Averaged over the six augmented AntiDeepfake models and five non-clean everyday chains, false alarms at the fixed
  threshold exceed those on clean audio.
- H3. Averaged over the six pairs, CVR is lower with augmentation than without. This concerns one augmentation recipe.
Inference: speaker bootstrap, 10,000 draws, seed 42, percentile intervals. For H2 development and test speakers are both
resampled, so threshold uncertainty is included. Seeds and pairs are averaged inside each draw; seed ranges are shown.

## In-house corpus
- In-house corpus (134 references, 318 clones, private): described as a cautionary case only. Its genuine labels
  were never verified, and a detector flags many of the third-party references. No hypothesis uses it.
