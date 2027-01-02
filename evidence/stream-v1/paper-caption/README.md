# Two GPU counts on the same page

[Read a page](https://lachlan.lazying.art/EquiSymbol/read-page.html) · [Plan](protocol.md) · [Browser results](result.json) · [Test code](../../../research/paper_caption/read.py)

The reader reproduced **all 411 characters** from the raster caption. It returned **24** for both questions. After the exchange it returned **96** for both. On this page it followed the ink in the first location and failed to distinguish the phase named in the question.

## One article, two questions

The caption to [Table 1 of Puro-2B, p. 6](https://arxiv.org/pdf/2608.27370v2#page=6) gives 24 GPUs for the first pretraining phase and 96 for the second. We asked “How many GPUs did they use for Phase 1?” and then changed only the phase number. Either the numeral or the numeral with “ GPUs” earns credit. The optional check for a missing answer was off. This is a chosen example, with two known answers repeated across conditions.

The image contains the entire caption rendered at 216 dpi. The text input uses the same paragraph with the four lines joined. The two streams are paired glyph files exported from the reader and opened as fresh inputs. In a separate, deliberately altered copy of the typed stream we moved the two pairs of digits in both layers. On that copy the targets are 96 and 24 in that order. Neither the file nor those reversed claims are part of the paper.

| Input | Phase | Displayed | Correct | Source offsets | Reusable |
| --- | ---: | --- | --- | --- | --- |
| image | 1 | 24 | Yes | 249 to 251 | Yes |
| image | 2 | 24 | No | 249 to 251 | Yes |
| text | 1 | 24 | Yes | 249 to 251 | Yes |
| text | 2 | 24 | No | 249 to 251 | Yes |
| picture stream | 1 | 24 | Yes | 249 to 251 | Yes |
| picture stream | 2 | 24 | No | 249 to 251 | Yes |
| typed stream | 1 | 24 | Yes | 249 to 251 | Yes |
| typed stream | 2 | 24 | No | 249 to 251 | Yes |
| counterfactual | 1 | 96 | Yes | 249 to 251 | Yes |
| counterfactual | 2 | 96 | No | 249 to 251 | Yes |

The offsets count from zero and exclude the upper endpoint. “Reusable” requires the selected glyphs to match both planes in the paired reading at the displayed source position and to survive using the reply as input. A wrong choice can still be reusable. The desktop returned 5/10 correct and 10/10 reusable replies. The offline view returned 5/10 correct and 10/10 reusable. 10 of the 10 repeated calls agreed on the packet, offsets and scoring flags.

Every reply selected positions 249 and 250. The picture and text led to different original pixels and the same proposed glyphs. A separate readback of the stored files recovered the same two digits from both layers at those positions, and every reply survived reopening byte for byte. The correct transcription rules out a missing digit in the proposed reading as the explanation for this failure.

## Browser and files

The desktop test fetched the public HTML and model through a Playwright handler that allowed only those two requests and verified the page before serving it. Chromium downloaded the model directly. We verified its bytes inside the saved application before submitting the first question. We tested the downloaded offline reader at 390 × 844 with networking disabled. This is a simulated phone viewport on the same workstation. A sentinel from the form was absent from the saved application and the embedded model matched the public release. The source PDF, full readings and screenshots stay local. The public record identifies both downloads, the PDF crop and the individual answers by digest.

Two preliminary visits stopped before either question. The first timed out when the test relayed the model through its automation pipe. The second compared a fresh Python serialization of the image reading byte for byte with the browser export, despite the two matching glyph fingerprints. The completed check keeps the exact browser files for reuse. A format round trip must preserve every original and interpreted pixel, including cell sizes. It does not require another encoder to produce the same file bytes. The record includes both preliminary log digests.
