# Quoting a picture and a written answer in order

Ask for an early form of a Chinese character and its English definition. One operation needs the original image. The other needs the printed marks individually, so they can be edited or used in another question. A writer can learn to choose both the row and its form in one decision. A drawing need not have a character code.

[Design](protocol.md) · [Geometry](theory.md) · [Data](data.json) · [Ink fit](fit-ink.json) · [Fixed fit](fit-fixed.json) · [Restoration checks](restoration.md) · [Output closure](sealed.json) · [Assessment](result.json) · [Recount](recount.json)

## Does the reader choose the right operation?

| Method | Chinese characters, complete pairs /128 | English words, complete pairs /128 |
|---|---:|---:|
| Previous Page writer | 53 | 26 |
| Ink, first title only | 57 | 81 |
| Fixed coordinates | 103 | 91 |
| Ink coordinates | 102 | 81 |
| Ink, supplied page | 122 | 83 |
| Ink, supplied page with rotated assignment | 15 | 77 |

Each domain contains 64 subjects asked about in two languages. A pair needs two correct mixed responses, one in each requested order, with all spelling, images, order and stops intact. It earns no credit for a single correct half. The comparison uses the earlier subjects again. Each Chinese character had been seen as an isolated mark. No assessment family occurred in the writer or locator training families. Source terms and data availability follow the [underlying page study](../page-alphabet/).

Relative to Page, Ink gained 52 pairs and lost three on characters (+38.3 percentage points, 95% interval +28.1 to +47.7). It gained 56 and lost one on words (+43.0, +33.6 to +52.3). Looking again at the heading brought 45 additional character pairs with no losses. It changed no word pairs. Fixed coordinates did at least as well as the physical coordinates in the observed totals. The experiment supports a trained distinction between operations and checking a heading. It gives no evidence that measured directions beat fixed directions. Rotation with a supplied page is much more disruptive for the characters than for words.

## What was trained?

Starting from [Page](../page-alphabet/), each successor trained 6,590,465 parameters on one pass through 12,288 prior training requests, on one RTX 4090 D. These are additional fitted parameters. Both systems still use the large shared visual language model, the heading reader and the local reference collection. All 6,144 responses, including separate image and spelling tests, were independently rechecked.

The first two restoration tests failed before evaluation. Batch and singleton calculations differed at the original numerical tolerance. A second check included discarded teacher positions. The [replay](replay.json) records the earlier failures and a matched calculation of every active position after removing the teacher suffix. The live prefixes and output codes agreed exactly at the same batch shape. There was no refit.

## Ask a local question

On the research workstation with the authenticated book collection and local weights installed, open `python -m equisymbol.field_desk --port 8198`. Choose **Illustrate → Quote entry**. Type a request in Chinese or English. No image attachment is required. The model reads the printed question, identifies a title, opens the local edition and emits a stream of original rectangles and letter forms. The browser displays the source with the answer. A missing or incorrect title can lead to an empty answer or the wrong entry. Compare the result with the page.

The local writer selects material from published entries. It cannot establish a disputed historical derivation or generate an original explanation in this mode. The general writer remains available through Send. No source volumes, private pictures, local weights or per-entry responses are included in the public release.

In the [local browser check](desk.json), the first four archived questions reproduced their title addresses, source pages, response packets, pixels and stop states. A typed request for the oracle-bone form and English gloss of 馬 returned 35 marks. Downloading and opening the EQG reproduced all of them. The reader correctly read *friendship* but returned an empty stream because that title was missing from the local edition. The ordinary question about a two-hour journey starting at noon returned 2 pm. These are interface checks on three selected prompts. They carry no accuracy estimate. The interface used one resident backbone. Its measured restore took 35.85 seconds and the process reached 18.14 GB of allocated GPU memory.

Two verifier attempts stopped early. The first initialized CUDA before the serving lease. The second lost a streamed response in Chromium's network cache. The final check retained the bytes from a duplicate of the browser's incoming stream. All four archived responses were also checked independently of the browser. The fitted writer, application, questions and scoring remained unchanged.
