# Amendment to the second plan

Written 2026-12-28, about 06:13 UTC, nine minutes after `PROTOCOL-2.md` was published. `PROTOCOL-2.md` and its hashes stay as they are.

## What had been seen
Scores of three public detectors (AASIST, wav2vec2-small and wav2vec2-large with augmentation) on ReplayDF and on the LibriSpeech test sentences with the loudspeaker chain, and the linear probe on ReplayDF. No EARS score, no other detector and no trained network.

## The fault
The impulse responses published with ReplayDF, on which our loudspeaker chain rests, do not cover the whole band. Above about 4 kHz they hold only noise in nearly all setups, and in some setups this starts near 2 kHz. The recordings made in the same setups do contain
the upper band: between 3.2 and 6.4 kHz the median level change from original to recording is 0.4 dB, against about 30 dB of loss in the responses, and the loudness contour above 4 kHz follows the original (median correlation 0.92; 0.35 for unrelated clips). Below 1.6 kHz responses and recordings agree well across setups.
Our loudspeaker chain is therefore closer to a strong low-pass filter with an echo than to a loudspeaker. We should have checked the responses against the recordings before publishing the plan. The check needs no detector score.

## Consequences
- X1, X4, X6 and X7 do not use the responses and are unaffected.
- X2, X3 and X5 are analysed and reported exactly as planned, inside the same Holm family, but with the statement that they do not test a loudspeaker. No conclusion about loudspeakers will rest on them.
- Results on the loudspeaker chain elsewhere (EARS, probe, trained networks) carry the same statement.

## Added, exploratory, no tests
`x2/colour.py` measures what each setup really does to the spectrum, from the played genuine clips and their unplayed originals, and applies it to the LibriSpeech test sentences in all four versions: alone (three setups per sentence), and after the real room that the sentence had in the first experiment (MIT survey). Together with
the first experiment's clean and measured-room scores this separates the colour of the equipment from the echo of the room. We will report false alarms and misses at the fixed threshold and at 5% false alarms, and, over setups, the rank correlation of the mean score change of genuine speech under this filter with the change really measured on ReplayDF's genuine clips.
Nothing had been scored with this chain when this was written.

## Corrections, about 06:19 UTC, still before anything was scored with this chain
A second AI system read this amendment and `x2/colour.py`. After its notes the spectra are taken over speech frames only, so that recording hiss is not mistaken for gain, and the filter is exactly symmetric. It also proposed to use only pairs of equal length; that would drop 31 of the 109 setups and changes the filters of the others by a median of 0.07 dB, so all pairs are kept. Two limits it named: each filter is estimated from the same ReplayDF clips it is later
compared with, so the correlation over setups says how much of the change is explained by colour and is no independent test; and the chain after an MIT room contains two microphones' colour.
