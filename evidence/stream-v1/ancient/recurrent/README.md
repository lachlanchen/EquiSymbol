# Reusing one filter across stroke scales

A four-pass optical encoder matches a printed character to an example supplied as an image. It reduces the learned parameter count from 908,352 to 8,004, a factor of 113.49. **When the correct entry is present**, the compact model lost 1.25 to 1.36 percentage points on three comparisons, within the two-point [tolerance specified before training](design.md). Its full response on one processor core took 2.56 ms per query against 8.50 ms. [With missing entries](missing/) the smaller encoder lost substantially more.

[Use the released filter and image album](../../../../models/glyph-stream/reading/stencils/) · [Measurements](result.json) · [Original address records](addresses.jsonl.gz) · [Recount](recount.json)

## What was learned

The [encoder](../../../../radial/stream_stroke_recurrence.py) processes a 48-pixel square. It uses the same grouped spatial convolution and channel mixer twice on each of two scales. Step-specific normalization allows the activation distributions to vary. An eight-channel view over sixteen overlapping patches gives a 128-dimensional unit vector. This is a test of the complete compact design. It does not isolate the effect of recurrence.

Both [fits](fit.json) used the original 20,400 training identities, schedule and distortions. The new fit made 32,768 updates of 320 examples each on one RTX 4090 D. Training took 222.84 s for 10,485,760 presentations. The discarded training classifier has 2,611,200 parameters. At test time the learner compares pictures by cosine. No code point, text description or language model chooses the entry. Queries and references use regular and central views for the first two panels. For the third, the reference vector averages supplied directions per identity and is normalized again.

## Transfer

| Query face | Identities | Queries | Small | Earlier | Pixels | Small minus earlier, 95% interval in points |
|---|---:|---:|---:|---:|---:|---:|
| Noto Sans CJK | 2,315 | 2,315 | 2,283 | 2,312 | 1,968 | −1.73 to −0.82 |
| Noto Serif CJK ExtraLight HK | 2,257 | 2,257 | 2,222 | 2,252 | 1,816 | −1.82 to −0.89 |
| Two reserved faces | 1,360 | 2,119 | 2,087 | 2,117 | 1,717 | −1.91 to −0.85 |

Counts are correct queries. For each interval 10,000 paired bootstrap draws give equal weight to each identity. The respective lower limits over normalized pixels were 12.14, 16.35 and 12.79 points. Against the earlier encoder, the small encoder gained one query and lost 30, 31 and 31 respectively. These are real losses even where the tolerance holds.

The first two panels share 2,257 identities outside the [earlier inventories](../outside/). The second is a new rendering of these identities. The [mask check](reservation.json) excluded ambiguous and repeated renderings while retaining all 2,315 competitors. Among these common cases the compact encoder changed from 2,226 correct to 2,222, gaining 7 and losing 11. The earlier encoder changed from 2,254 to 2,252. The last panel uses the [original 21,760-way reference index](../reading/plan.md). For AR PL KaitiM Big5 the compact encoder gave 750/759 and for Noto Serif CJK TC Black it gave 1,337/1,360. It recovered every available print of 1,328 identities against 1,358 for the larger model.

| First paired change, in query order | Query | Correct reference | Small | Earlier |
|---|---|---|---|---|
| Sans gain, position 1404 | ![source](examples/original-gain-source.png) | ![reference](examples/original-gain-reference.png) | ![small](examples/original-gain-small.png) | ![large](examples/original-gain-large.png) |
| Sans loss, position 157 | ![source](examples/original-loss-source.png) | ![reference](examples/original-loss-reference.png) | ![small](examples/original-loss-small.png) | ![large](examples/original-loss-large.png) |
| ExtraLight gain, position 692 | ![source](examples/light-gain-source.png) | ![reference](examples/light-gain-reference.png) | ![small](examples/light-gain-small.png) | ![large](examples/light-gain-large.png) |
| ExtraLight loss, position 73 | ![source](examples/light-loss-source.png) | ![reference](examples/light-loss-reference.png) | ![small](examples/light-loss-small.png) | ![large](examples/light-loss-large.png) |

The query bitmaps are renderings from Noto Sans CJK and Noto Serif CJK. The reference pictures are rendered from HanaMinA and HanaMinB by the GlyphWiki Project. The examples are the earliest improvements and regressions in the fixed lists, shown as original output pixels.

## Cost per glyph

| Work, median of five sweeps | Small | Earlier | Ratio |
|---|---:|---:|---:|
| CPU feature, one at a time | 969 µs | 6,797 µs | 7.02× |
| CPU feature, batch of 256 | 925 µs | 10,951 µs | 11.83× |
| GPU feature, one at a time | 499 µs | 833 µs | 1.67× |
| GPU feature, batch of 256 | 5.69 µs | 49.81 µs | 8.75× |
| CPU through the returned picture | 2,561 µs | 8,498 µs | 3.32× |

The [CPU](cpu.json) and [GPU](cuda.json) clocks used the same first 256 sources after one warm-up, with the two encoder orders alternating. Features include both views. CPU delivery uses a prepared bank, one input, the two-factor address and the selected pixels through a lossless sheet. Building this bank took 2.79 s or 23.94 s respectively. All 256 returned positions and picture hashes matched the batch run for each arm. Different workloads, fonts and processors may give different rates.

The compact FP32 file is 35,448 bytes including inference statistics. The full file is 3,654,024 bytes. Both still need 1,185,280 bytes of reference directions in the first panel and 11,141,208 bytes of serialized directions for the third, in addition to the original reference pictures. This is a reduction in the weight file, with much smaller savings for the whole dictionary. The result puts no bound on language performance.

## How the packets were checked

Each address was emitted in the normal and cyclically shifted reference orders. The [independent recount](../../../../research/recount_stroke_packets.py) enumerated the sign rows for each factor directly. It matched all 40,146 addresses, all 27,432 individual RGBA returns from the two single-example panels, the first discordant examples and the paired estimates. The third panel returns indices into an aggregate bank. It has no single original picture associated with each average. The [original comparison](freeze.json) also reproduced all earlier learned and pixel selections in the two reused panels.
