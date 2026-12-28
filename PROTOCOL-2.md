# Second experiment: unseen genuine speech and real loudspeakers

Written 2026-12-28, after the first experiment (`PROTOCOL.md`) was analysed and before any clip described here was scored by any detector.
This file, the sentence list and the code are hashed in `results/freeze2.json` and published as a release of this repository before any of these clips is scored, so the hosting service's time stamp shows the
order. To save paid time the GPU machine was already on by then, installing software and cloning the sentences; scoring and training were blocked until publication (`done/frozen` in `x2/box.sh` and `x2/train.sh`). No separate development split is used here: the analysis code was tested on simulated scores (`x2/fake.py`). Plan and code were reviewed by a separate AI agent before the freeze, and corrected; the changes are listed at the end.

## Why
Two limits of the first experiment. (1) The public detectors were trained on speech derived from LibriSpeech and VCTK, so its genuine test speakers may be known to them. (2) Its rooms were applied by
convolution, without a loudspeaker or a second microphone.

## Data
- **EARS** (107 speakers, anechoic, 48 kHz, CC BY-NC 4.0). It is not in the published training list of the AntiDeepfake models. Per speaker, seed 42: one unscripted reference (8 to 15 s, above 11 s when possible),
  four unscripted targets (5 to 11 s) from another recording, and two read passages (5 to 14 s). Unscripted speech is cut only inside pauses and transcribed with Whisper medium.en; the clones read that transcript.
  Speakers with fewer suitable passages contribute fewer sentences. EARS has strong rumble below the voice, which a clone would lack, so every version gets the same 80 Hz high-pass first (`x2/hp.py`).
- Each EARS sentence is cloned with the same three systems and settings as before (Chatterbox, F5-TTS v1, Qwen3-TTS-1.7B-Base). Same exclusion rule: a sentence leaves in all versions if any clone's word error
  rate exceeds that of the genuine clip by more than 0.30 or its length is outside 0.5 to 2 times the genuine one.
- **ReplayDF** (Müller et al. 2025, CC BY-NC-SA 4.0), all English clips: 4,360 genuine and 4,360 synthetic (Bark, VITS, XTTS v1.1, XTTS v2) really played by a loudspeaker and recorded by a microphone in 109
  setups. (The published metadata has 8,800 rows; one setup is listed twice and counted once here.) The unplayed originals of the genuine clips come from the public M-AILABS corpus. The originals of the synthetic clips are behind an access form and are not used.
- **Loudspeaker chain**: the measured impulse response (loudspeaker, room and microphone together) of a ReplayDF setup, applied by convolution (`x2/ir.py`). Setups whose response is mostly noise (more than 1% of
  the energy in the second after the kept part) are left out, which keeps 86 of 109. Decided from the responses alone.

## Conditions
- EARS: the six everyday chains, the MIT measured rooms, and the loudspeaker chain with one setup per sentence.
- LibriSpeech test sentences of the first experiment, all four versions: the loudspeaker chain, three setups per sentence.
- ReplayDF: played clips and unplayed originals, levelled and cut like all others.
- The same 13 public detectors and the frozen XLS-R-300M features. Nothing is trained or tuned on EARS or ReplayDF.

## Networks trained with and without rooms (`x2/train_rooms.py`)
The probe in X6 is a linear classifier on frozen features. To see whether the same holds for a detector trained end to end, XLS-R-300M is fine-tuned on the development sentences kept in the first experiment (413 genuine,
413 per cloning system, the same as for the probe) in four versions: *no room* (clean, editing pipeline, MP3, Opus, phone line), *six* (the same plus the simulated room), *measured* (the same five plus real rooms from the MIT survey, none of
which is a ReplayDF setup) and *clean* only. Every clip is heard once per epoch through one chain drawn at random from the version's list, so all versions see the same number of clips and steps, in the same order, from the same
starting weights. 4 epochs, batch 32, learning rate 3e-5 (new layer 1e-3), fixed in advance; no early stopping, and nothing is chosen on test data.
- Main block: all three cloning systems in training, five seeds, tested on ReplayDF (other synthesis systems, other speakers, really played).
- Second block: one cloning system left out and tested, on EARS and on the LibriSpeech test sentences, up to two seeds. A seed counts only if all three systems finished.
  The MIT rooms on EARS come from the same survey as the training rooms of the *measured* version, so that one cell is not a test on new rooms.
The runs go in a fixed order (main block first). The machine is switched off after two hours at most, so later runs may be missing; a seed counts only if all four versions finished, and the number of finished seeds is reported.

## Thresholds
- Fixed: 5% false alarms on clean LibriSpeech development speech, as before.
- Local: 5% false alarms on clean genuine EARS speech. Set on one half of the speakers, used on the other half, both ways.
- Matched: 5% false alarms on the genuine clips of the condition being tested. Describes separation, not error in use.

## Primary hypotheses (two-sided, Holm over the seven; X1 to X5 are averages over the six augmented AntiDeepfake models)
- X1. EARS, local threshold: more clones are missed after the simulated room than on clean audio.
- X2. EARS, local threshold: more clones are missed after the loudspeaker chain than on clean audio.
- X3. LibriSpeech test, fixed threshold: more clones are missed after the loudspeaker chain than on clean audio.
- X4. ReplayDF, fixed threshold: really playing and recording genuine clips changes their false alarms. We expect an increase, as with the measured rooms.
- X5. Over the usable setups, the mean score of synthetic clips really recorded in a setup correlates (Spearman) with the mean score change of our clones convolved with that setup's response. We expect a positive
  value. This tests only whether convolution ranks setups in a similar order as real recordings do, not whether the size of the shift is right. We would call 0.6 or more good agreement. Reported beside it: the ceiling that
  the split-half reliability of the two sets of means allows, and the same correlation for genuine speech.
- X6. ReplayDF, matched threshold: a linear probe on frozen XLS-R features misses fewer really played synthetic clips when its training data (first experiment, development speakers) hold all six chains than
  when they hold the same chains without the simulated room. The contrast with a probe trained on clean audio only is reported without a test, because it also changes the other chains and the amount of data.
- X7. ReplayDF, matched threshold: the network trained on *six* chains misses fewer really played synthetic clips than the network trained on the same chains without the simulated room (mean over seeds).

## Reported without tests
False alarms at the fixed threshold on EARS (does a LibriSpeech threshold transfer?); V, C and C/V on EARS; unscripted against read speech from the same speakers, at the fixed and at the matched threshold; misses on ReplayDF at the fixed threshold and at 5%
false alarms on the unplayed originals; AUC and EER per detector; misses by strength of the loudspeaker chain; models without augmentation; the probe on EARS, and a probe trained with MIT rooms instead of the simulated room; for the trained networks, measured against simulated rooms, clean training,
AUC, misses per ReplayDF synthesis system, results at a threshold fixed on clean LibriSpeech test speech, and the second block; X5 with played minus original for the genuine clips, and with the direct-to-reverberant ratio of a setup in place of its full response; X4 for each reader, and for clips whose played and original versions have the same length within 0.5 s.

## Inference
10,000 bootstrap draws, seed 42, percentile intervals. EARS and LibriSpeech: speakers are resampled; for the fixed threshold the development speakers are resampled too. X2 and X3 treat the usable setups as given; a sensitivity
run resamples the setups too. ReplayDF: setups are resampled (not source clips, although an original can be played in more than one setup), and for X7 the training seeds too. Its genuine English clips come from only four readers, so results there hold for these readers.
Before anything is read, the development clips of the first experiment are rendered and scored again. The analysis stops if their scores do not match the old ones (correlation above 0.995 and mean shift under 0.02 standard
deviations for every detector).

## Known limits, stated in advance
- ReplayDF's four English readers (Judy Bieber, Elizabeth Klett, Elliott Miller, Mary Ann) are also LibriSpeech training speakers, and its synthetic clips come from MLAAD. Both sources are in the detectors' training list, so false alarms on the unplayed
  originals may be unusually low, which would enlarge the change in X4. EARS is the unseen source, and it has no real loudspeaker recordings.
- The synthetic ReplayDF clips have no unplayed counterpart here, so for them we report levels, not changes.
- EARS speech is dry and anechoic. A shift against LibriSpeech mixes the new corpus with the absence of any room.
- Convolution leaves out loudspeaker distortion and background noise.

## Changes after the review, before the freeze
X5 no longer claims that convolution is a fair stand-in, and has a stated benchmark and ceiling. X6 compares six chains with the same chains without the room, instead of with clean audio. Duplicate ReplayDF rows are counted once. Genuine EARS
clips are rendered on the same machine as their clones. The reproduction check, the sensitivity run over setups and the per-reader results were added. The trained networks (X7) were added after that review. A second AI system then read plan and code, still before the freeze. From its notes: the networks train on the same kept sentences as the probe, a second-block seed must be complete, read and
unscripted speech are also compared at a matched threshold, and the MIT-room probe, the per-system misses and the two extra correlations were added.
