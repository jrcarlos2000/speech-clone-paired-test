# Protocol: does a clone detector hear the voice or the recording chain?

Status: DRAFT v1, written before any controlled-study clone has been scored. It will be frozen (SHA-256 recorded in
`results/freeze.json`) after the development split is analysed and before any test-split score is opened.

## Question
A detector's score can move for two reasons: the speech was synthesised, or the file went through a different recording
chain (codec, resampler, loudness tool, phone line, room). Benchmarks usually confound the two. We cross them.

## Controlled study (public data)
- Speakers: LibriSpeech. Development = dev-clean + dev-other (73 speakers). Test = test-clean + test-other (73). Disjoint.
- Per speaker (seed 42): 1 reference recording (8 to 15 s) and 6 other sentences (5 to 11 s). 438 sentences per split.
- Four versions of every sentence: the genuine recording, and zero-shot clones of the SAME speaker reading the SAME text
  from three open systems with different designs: Chatterbox, F5-TTS, Qwen3-TTS-1.7B-Base.
- Chatterbox watermark is switched off at generation and studied as a chain (below), so it cannot act as a hidden label.
- Exclusions, fixed now: a sentence is dropped in ALL versions if any clone has Whisper WER > 0.30 against the text beyond
  the genuine recording's own WER, or a duration outside 0.5 to 2.0 times the genuine one. Counts are reported.

## Chains (each applied identically to all four versions)
Levelling before and after every chain: mono 16 kHz, edge-silence trim, -23 dBFS RMS. Detectors see the same centred 4.04 s.
- Everyday: clean; pipeline (time-stretch 0.92-1.07, loudnorm, 3 s pad, 44.1 kHz: the in-house production chain);
  mp3 32 kbps; opus 16 kbps; phone (300-3400 Hz, 8 kHz mu-law); room (synthetic reverberation + noise at 15-25 dB).
- Neural, exploratory: EnCodec 24 kHz at 6 kbps; Perth watermark.

## Detectors (score: higher = more synthetic)
- Pretrained, zero-shot: AASIST (ASVspoof 2019 LA); AntiDeepfake wav2vec2-small, wav2vec2-large, MMS-300M, MMS-1B, XLS-R-1B,
  XLS-R-2B, each trained WITH and WITHOUT data augmentation (6 matched pairs).
- Trained here on the development split only: (a) logistic regression on hand-made signal features; (b) logistic
  regression on frozen XLS-R-300M embeddings; (c) AASIST fine-tuned end to end.

## Estimands
1. Authenticity AUC: P(clone scores above genuine), chain held fixed, averaged over the 6 everyday chains and 3 systems.
2. Chain sensitivity: with authenticity held fixed (genuine only), |2 AUC - 1| between two chains, averaged over the 15
   pairs of everyday chains. 0 = the detector ignores the chain. Reported next to a within-sentence permutation null.
3. False-alarm shift: threshold set at 5% false alarms on clean development genuine speech; false-alarm rate on test
   genuine speech under each chain. Also the miss rate at the same threshold.
4. Confounded training: training clips follow "genuine -> chain A, clone -> chain B" with probability rho in
   {0.5, 0.75, 0.9, 0.95, 0.99, 1}. Test AUC with the allocation kept (aligned) and swapped (reversed). Averaged over the
   30 ordered pairs of everyday chains for (a) and (b); one fixed pair (genuine mp3, clone opus) and 3 seeds for (c).

## Primary hypotheses (test split, two-sided, Holm over the five)
- H1a-c. For each trained detector, reversed-allocation AUC is lower after rho = 1 training than after rho = 0.5.
- H2. Averaged over the six augmented AntiDeepfake models, the false-alarm rate averaged over the 5 non-clean everyday
  chains exceeds the clean false-alarm rate.
- H3. Averaged over the six pairs, chain sensitivity is lower with augmentation than without.
Inference: speaker bootstrap, 10,000 draws, seed 42, percentile intervals. Everything else is exploratory.

## In-house study (observational, private audio, aggregates only)
134 genuine reference recordings (several languages) and 318 clones (53 voices x 6) from our own production pipeline, plus
300 genuine Malay FLEURS recordings. Remove the format differences one at a time (rate, trim, loudness, shared codec) and
re-measure. Negative control: AUC between the two GENUINE sets, which an authenticity detector should leave at 0.5.
Intervals resample voices.

## Known limits, stated in advance
LibriSpeech was itself distributed as MP3 before release, so genuine audio carries an upstream chain the clones lack; the mp3
condition only partly addresses this. AntiDeepfake may have seen LibriSpeech-derived speech in training. Two of the
chains are simulated. Three cloning systems are not all cloning systems. Read English speech only.
