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

## Drawing the answer first

Open the [local visual path](http://127.0.0.1:8180/?mode=reference&ink=path) to inspect marks before their code addresses are read back. The [alternative view](http://127.0.0.1:8180/?mode=reference&ink=mass) adds the probabilities of paths that share a visual prefix. An uncertain single sign goes straight through as a picture in either view. A document with several cells continues through the page reader.

The [browser comparison](visible-browser.json) used the first correct match, wrong match and preserved input in the original panel. Two languages, two input formats and three decoding policies gave 36 requests. All 24 linked replies agreed byte for byte with the archived model output, including replies about the wrong character. All 12 abstentions returned the one original cell. Across both visual views the browser checked 4,844 individual choices. Changing the first illustrated step changed the answer. A forged prefix was rejected and undo restored the file byte for byte.

In the first implementation the visual mode bypassed the single-drawing confidence check. An uncertain image instead reached the generic page writer, where a verification sum in single precision stopped the writer on its 58th action. Recomputing only that check in double precision preserved the choice and its original probability. The three policies now use the same initial drawing decision. A [separate check](browser.json) covers the original standard view.

## Cost and verification

The [CPU field comparison](projection.json) covered the input drawing, question and complete saved output on the six first cases above. On one CPU core the median time to pass 1,616 positions through the feature layer fell from 7.178 to 2.340 seconds. All 471 feature packets and their positions were byte-identical on four passes with each backend. This factor of 3.07 applies only to the feature projection. Generating language takes additional time. The desk accepts `--fast-field` with `--glyph-reader` to compile the same local C kernel.

The [native model](native.json) processed 1,280 distinct requests in 187.14 seconds and the [partner](small.json) took 474.59 seconds for the same requests on one RTX 4090 D. These are batched generation times, excluding loading, optical work and grading. The inputs shared identical calls across conditions. Each model reached its end symbol on all 1,280 calls. Reconstructing the 4,096 logical replies tested 8,055 image actions. Both model results were sealed together before scoring. The independent check reproduced the counts and 29 intervals. Individual source pictures and pages remain local.
