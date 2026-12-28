# Licences by part

| Part | Licence |
|---|---|
| Code (`box/`, `src/`, `x2/`) | MIT, see `LICENSE` |
| Paper, figures, protocols, documentation, results (`paper/`, `results/`, `*.md`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Sentence list from LibriSpeech and VCTK (`manifest.csv`) | CC BY 4.0, as the sources |
| Sentence list from EARS (`manifest2.csv`) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), not for commercial use |
| Per-clip scores, metadata, filters and features (`cache/`, releases `features-v1` and `features-v2`) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not for commercial use |

The last row takes the strictest terms among its sources: EARS and the F5-TTS weights are CC BY-NC 4.0, the AntiDeepfake weights CC BY-NC-SA 4.0. The ReplayDF dataset card names CC BY-NC 4.0 in its metadata and "Attribution-NonCommercial-ShareAlike" in its text. We follow the stricter of the two.

No audio is included, neither genuine nor cloned. Whoever regenerates the clones needs the source corpora and the weights of the cloning systems, under their own licences (see the table in `README.md`).
Please do not use the scripts to clone a person who has not agreed to it.
