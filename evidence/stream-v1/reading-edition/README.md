# Can the writer put a drawing in its answer and read it again?

[Open the interactive recordings](https://lachlan.lazying.art/EquiSymbol/marks.html) · [Ask your own question on one GPU](usage.md) · [中文使用](usage.md#直接用中文提问) · [Trace an answer](desk.md) · [Generation protocol](protocol.md)

Type a question about 水. The reader can open a page, give the early and late drawings back in a sentence and save them to a new document. The openings, choices and comparison all come from models. In this example both drawings belong to the right entry and follow the question's order. The comparison misses four side marks in the first drawing. See [the source illustrations and the complete answer](desk.md).

[![Two original drawings of 水 among 279 cells of an answer](samples/water.png)](samples/water.eqg)

A typed question, token IDs, a glyph stream and a photograph all reach the same visual writer. Printed questions are the default. A page supplies an ordered local alphabet. In illustrated mode a citation binds the referenced drawing to the stream as the writer makes its digit decision. The display, the saved packet and the next question can all use the original pixels. The text view alone cannot reconstruct a drawing. The [reader](../../../equisymbol/ilm_reader.py) also offers ordinary conversation and a separate page evidence mode.

## Drawing selection on two editions

The [64 historical pages](../scan-alphabet/sources.json) had already served in earlier comparisons. Each page has one Chinese and one English question in opposite orders. Both now ask for a brief comparison when two different forms are present. We counted the ordered sequence of drawings in finished responses. The camera located 432 of 448 reference regions and opened 62 pages. Both missed pages remain in the denominator.

| What the writer saw beside the drawing | Exact turns / 128 | Both turns / 64 pages | Both by edition / 32 | Two distinct drawings / 84 |
|---|---:|---:|---:|---:|
| Original caption letters set horizontally | 41 | 9 | 6, 3 | 36 |
| Caption reader's predicted spelling | 48 | 12 | 5, 7 | 39 |

Spelling gained four complete pages and lost one. The paired difference was +4.69 percentage points with a 95% interval of −1.56 to +10.94, from 10,000 page samples within editions. Neither method reached a majority. Requiring eight alphabetic characters as well as the correct drawings left 24 and 33 turns respectively. That weak check says nothing about the accuracy of an explanation. The [earlier compact reader](../scan-alphabet/) returned the ordered drawings alone on 122/128 requests, including 61 complete pairs. Its shorter task lacked this additional request. On two constructed parcel sheets in two languages, all eight choices followed the requested mark when its position changed.

The ordinary page camera produced 9,250 boxes on the same historical pages. The [window partition](windows.md) improved the worst display scale on all 64 pages relative to dividing boxes equally among the same number of windows. The mean across pages rose from 0.466 to 1.000. This measures viewing geometry. It does not measure comprehension. [Proof check](proof.json) · [Outputs and costs](write.json) · [Closure](sealed.json) · [Measurements](result.json) · [Independent overlap matching and recount](recount.json)

## Can the model distinguish two glyphs of the same character?

We took the two original 水 drawings out of the recorded answer. We placed one drawing twice and the other once in all six orders and asked which positions agreed. In one layout the question and drawings share a single glyph stream. In the other, the drawings form a separate page. The [browser check](kit/inspection.json) preserved every selected pixel. The writer often identified the same character in all three positions without distinguishing the pictures.

| Question and layout | Original / 6 | Ink / 6 |
|---|---:|---:|
| Chinese, one stream | 0 | 1 |
| Chinese, separate page | 0 | 0 |
| English, one stream | 1 | 1 |
| English, separate page | 0 | 5 |
| Total | 1/24 | 7/24 |

The outer positions match in the first arrangement. Ink [answers correctly](reuse/84644821a3c243c710bfecc6b3a2bf35775369b352fe8e859a769beca035b1d1.png) on the separate English request and [calls all three identical](reuse/0b6be8cbe68a6ea985f624c29c0352abda02d42b92f9a6fccb07ed85d0c61bcd.png) on the single Chinese stream. Nine original replies reached 96 decisions. Nine Ink replies failed to identify positions. One model reviewer knew the arrangements. Only a clear pair in a finished answer counted. This is a diagnostic on one atlas entry. [Question and order rule](reuse.md) · [Every reply and file digest](collected.json) · [Visible answers](reuse/) · [Decisions](review.json)

## Cost and scope

The historical run processed 264 requests. Eight were unavailable. The remaining 256 used 22,376 decisions including 1,164 picture commitments, with 49 responses capped at 192. The GPU interval on one RTX 4090 D was 684.29 seconds including 21.63 for setup, 70.69 for ingestion, 5.25 for the specialist camera and 573.52 for writing. The allocator peaked at 16.86 GiB. The board counter advanced by 164.63 kJ. This excludes host energy. The full research configuration had 8,825,971,572 parameters including the 8,767,123,696 shared Qwen3-VL-8B-Instruct parameters. The public configuration omits the 182,551-parameter historical page camera. The historical books, that camera and the research shelf remain local. The [sparse installation](desk.md) uses the public atlas and the separately cached backbone.

The first attempt to time the re-entry check asked for a CUDA synchronization before acquiring the device. It exited before model load. Its private log digest was `debedb5bf9264e740bed01475776664b8e705f5fded52fd5d9c16e61078f882f`. The [completed run](../../../research/reading_edition/collected.py) uses the host clock outside the device reservation.
