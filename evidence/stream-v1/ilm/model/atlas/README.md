# One visual request for the writer and the historical atlas

The [atlas](../../../ancient/chronicle/) needs two decisions. A neural reader finds the requested sign and chooses the sequence of historical forms. A catalogue matches the selected picture to an entry and supplies the illustrations. Those two stages had a striking disagreement on the writer's print. The reader located 6,019 of 6,882 subjects. **The catalogue recognized none of the selected pictures.**

A conversion based only on exact cell images gave **5,328 complete replies**, compared with 5,497 on the atlas's own print. The gain measures compatibility between two known printing systems. It does not measure a general improvement in reading or in the free composition of answers.

A [follow-up on fallback drawings](complete/) recovered all 175 mismatched question images. It matched every original atlas reply on these prompts, including the errors. The first comparison below remains the control for the writing study.

## Complete replies on the registered questions

| Request | Cases | Atlas print | Writer print | Converted | Gain over writer print, 95% interval (pp) |
|:---|---:|---:|---:|---:|---:|
| English | 1,280 | 1,241 | 0 | 1,217 | +93.1 to +96.8 |
| Chinese | 1,280 | 1,170 | 0 | 1,147 | +87.5 to +91.6 |
| Heading alone | 256 | 254 | 0 | 249 | — |

Each full question group covers five instructions for each of the same 256 subjects. The paired intervals resample subjects together, with 10,000 draws. Both gains over the unchanged questions have positive lower limits. Compared with the atlas's original type, the losses were 1.88 points (interval 0.39 to 3.67) and 1.80 points (0.39 to 3.52). The [predeclared rule](protocol.md) uses the point loss within two points. **That rule passed.** The intervals allow larger losses. All measurements reuse the original prompts.

Credit requires the subject position, catalogue row, ordered stages, natural end and actual pictures, including the absence of a requested image where appropriate. The [full results](result.json) also cover changed subjects, alternative forms and missing entries. On the 1,056 questions about absent entries the original and converted streams both rejected 1,042. Each returned an entry in error for the other 14. We count none as a full illustrated reply.

## How the handoff works

The offline [converter](../../../../../radial/offline/atlas_bridge.js) uses two public print inventories. At construction time a shared character connects its two drawings. At run time only the dimensions and the actual RGBA samples of the writer's mark reach the converter. It leaves a drawing alone when there is no destination or more than one distinct destination. The original is always available. This conversion is one way. The atlas contains 28,555 distinct destination pictures for 28,599 character codes.

For an input picture $a$ and output picture $b$, let $n(a,b)$ count the shared characters with that pairing. All instances of $a$ get the same decision. No deterministic conversion can match more than $\sum_a \max_b n(a,b)$ characters, and choosing a most frequent output in each class attains the sum. A random mixture cannot raise this limit. The [formal result](https://github.com/lachlanchen/ImagizedLanguageModel/blob/main/formal/ilm_theory/IlmTheory/Graph.lean) allows several acceptable answers per input. Here each character has one target drawing.

The [full enumeration](map.json) reached the ceiling of 28,032 correct matches. Only one picture already agreed. The remaining 503 writer cells had no destination and passed through unchanged. The writer has a distinct key for every entry. The test suite also covers conflicting keys, transparency and unknown signs.

## What remains different

We [recorded both views](freeze.json) for each of 6,882 questions before joining the earlier answers. The two runs made 13,764 decisions in one offline Chromium session. Its only page request was a local file. The run took 70.0 seconds with one CPU core and a peak of 2.045 GiB including the browser. A separate [replay](../../../../../research/ilm_model/atlas/score.py) reconstructed the input images, decoded the output addresses and verified the returned picture bytes for all three conditions.

Of 264,852 input positions, 227,864 were converted, 36,813 already matched and 175 had no destination. The converted question matched the original atlas image in 6,707 cases. All 6,707 preserved the complete decisions and scores. Across the full set, 169 correct atlas replies were lost and none gained. The simplified-character comparison covers 225 instructions in each language, with 35 changed question images in each set. Exact replies fell from 218 to 183 and from 206 to 174.

The writer can also draw a boxed hexadecimal fallback for an unsupported code point. The registered conversion had no row for such an image. Extending the inventory is a separate test. The atlas returns illustrations from Wikimedia Commons. Its [sources and licences](../../../ancient/chronicle/sources.md) and the separate [writer experiment](../../../page-encoder/writing/glyph-law/student/) give the scope of the two systems.
