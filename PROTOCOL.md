# Protocol v3: does a clone detector hear the voice or the recording chain?

Written 2026-12-27 after an adversarial design review (`reviews/protocol-agy.md`) and before any controlled-study clone was
scored. v1 and v2 are kept in `reviews/`. v3 adds H4 and miss rates after looking at development scores, before any test score was opened (see Amendments). The analysis code is developed on the development split, then this file and the code are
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
- Room parts, exploratory (3, added in v3): the room chain's reverberation alone, its noise alone, and a measured impulse response from the MIT survey
  (270 places, no noise), drawn per sentence.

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
   (mp3/opus, clean/room, clean/phone) x 3 seeds. rho = 0.95 and 0.5 are run first, then 1.0; the linear models also use 0.9 and 0.99.

## Primary hypotheses (test split; two-sided; Holm over the seven)
- H1a-d. For each of the four trained detectors, swapped-allocation AUC is lower after rho = 0.95 than after rho = 0.5: 5%
  counter-examples do not remove the shortcut. (rho = 1 is reported as a replication of Shim et al. 2023.)
- H2. Averaged over the six augmented AntiDeepfake models and five non-clean everyday chains, false alarms at the fixed
  threshold exceed those on clean audio.
- H3. Averaged over the six pairs, CVR is lower with augmentation than without. This concerns one augmentation recipe.
- H4 (added in v3, from development data). Averaged over the six augmented AntiDeepfake models, the three systems and the chains mp3, phone and
  room, the share of clones missed at the fixed threshold is higher than on clean audio.
Inference: speaker bootstrap, 10,000 draws, seed 42, percentile intervals. For H2 development and test speakers are both
resampled, so threshold uncertainty is included. Seeds and pairs are averaged inside each draw; seed ranges are shown.

## Amendments in v3 (2026-12-27, development scores seen, test scores unopened)
- On development data most chains lowered the scores of genuine speech and of clones, so errors moved to the clone side, which v2 did not measure.
  Added: misses at the fixed threshold per chain with intervals; both error types at each model's own zero threshold; H4. H1 to H3 are unchanged,
  including H2, which development data suggested might fail.
- The room chain hid most clones from detectors that caught them on clean audio. Added its two halves and measured rooms, to see what does it and
  whether it is an artefact of the synthetic response.
- The training schedule of the two fine-tuned networks was settled from training loss alone (development data), before any trained model's test score was
  looked at: AASIST 6 epochs at 1e-4; XLS-R 3 epochs at 3e-5 for the encoder and 1e-3 for the new output layer. A first XLS-R schedule (4 epochs, 1e-5 for both)
  was dropped after one run because its training loss had hardly moved. Mixed precision (bf16). Runs that do not finish before the machine is
  shut down (rho = 1.0 comes last) are reported as missing.
- Speech recognition for the exclusion rule uses Whisper medium.en through Hugging Face Transformers in batches.
- Added an implementation check: 1,000 random In-the-Wild clips against the published equal error rates of the 13 public detectors.

## In-house corpus
- In-house corpus (134 references, 318 clones, private): described as a cautionary case only. Its genuine labels
  were never verified, and a detector flags many of the third-party references. No hypothesis uses it.
