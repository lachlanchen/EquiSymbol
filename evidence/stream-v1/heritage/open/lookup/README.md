# Asking about an unlabelled drawing

A reader can submit one historical form with a question about two other periods. The model retains the input image, identifies a candidate article from the strokes and writes a mixed stream. Each illustration in the reply is an image from the article. The question contains no transcription of the input.

Of **256 drawings**, the reader opened **144 articles** and got **135** right. On those 135 drawings the native writer answered both questions correctly, including the quoted passage and the two original pictures in the requested order. The nine incorrect links cost both answers each. Another 112 drawings stayed unlabelled. The result is 93.75% among accepted drawings and **52.73% of all submitted drawings**. A reading is a suggestion that the user can check against the source.

[Design](design.md) · [Method](protocol.md) · [Examples selected](selection.json) · [Input checks](readings.json) · [Output archive hashes](freeze.json) · [Scores](result.json) · [Independent recount](recount.json)

## What failed?

There were two questions per family. One used English and the other Chinese, with the order of the pictures reversed. A complete answer needs the right article, character, tone-marked reading, two exact pictures in order and a natural stop. The stricter score also requires the source statement. The two final columns use the [compact Qwen partner](../../../glyph-dialogue/) with the project's own visual reader.

| Source of the article | Questions | Native complete | With statement | Partner complete | With statement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accept only confident matches | 288 | 270 | 270 | 270 | 268 |
| Same rule counting all refusals as misses | 512 | 270 | 270 | 270 | 268 |
| Take first choice on every drawing | 512 | 358 | 358 | 358 | 354 |
| Take the earlier reader's first choice | 512 | 375 | 375 | 376 | 372 |
| Exchange drawings between families | 512 | 0 | 0 | 0 | 0 |
| Supply the correct article | 512 | 511 | 511 | 512 | 505 |

The unscreened reader identified 122 of 165 EVOBC, 49 of 78 Hanziyuan and 8 of 13 OBIMD inputs. For the native writer all 154 primary errors followed a wrong article. Exchanging drawings reduced the complete rate by 69.92 percentage points (paired 95% interval 64.45 to 75.39). Relative to the earlier eye, the change was −3.32 points (−7.42 to +0.78). The result supports consulting an article with the confidence check. It gives no evidence of a general accuracy improvement over the earlier eye.

All 256 editorial families and at least one illustration per article appeared in earlier writing supervision. The particular query drawings were held out. The compact partner had adapted to 181 of the 256 families. This tests a new writing of a familiar character. Historical dating, interpretation of previously unknown writing systems and the truth of the edition's claims remain open.

## Using the reader locally

With the local visual checkpoint and the enrolled books installed, run

```bash
python -m radial.stream_drawing_dialogue sign.png \
  'Which character is this? Give its Mandarin reading and show its bronze and seal forms.' \
  --release eb8a5174d545ce5a1012d03dc80df3e6323dcc32e2b3bd0aa9ff2efba0e32ce4 \
  --out result
```

A single unencoded cell in an `.eqg` file is also accepted. Keep the returned query and article with the answer when checking provenance. The [personal example reader](../absence/) supports a different task, comparing a new mark with drawings you supply without a character name.

## Cost and verification

The [native model](native.json) processed 1,280 distinct requests in 187.14 seconds and the [partner](small.json) took 474.59 seconds for the same requests on one RTX 4090 D. These are batched generation times, excluding loading, optical work and grading. The inputs shared identical calls across conditions. Each model reached its end symbol on all 1,280 calls. Reconstructing the 4,096 logical replies tested 8,055 image actions. Both model results were sealed together before scoring. The independent check reproduced the counts and 29 intervals. Individual source pictures and pages remain local.
