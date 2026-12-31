# Asking another question about the same picture

With both streams saved, all 26 answers to questions about cyclone reports retained the same glyphs, positions and probabilities. The reader could still show the marks it quoted. Nine of the 26 answers were exact and correctly located. Only one report had two such answers.

[Page](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/evidence/stream-v1/paired-stream/example/page.eqr) · [First question](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/evidence/stream-v1/paired-stream/example/first.eqr) · [Second question](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/evidence/stream-v1/paired-stream/example/second.eqr) · [How to open them](../../../docs/glyphs.md) · [Study plan](protocol.md)

## What a crop leaves out

On a screenshot the camera locates marks and proposes what each one looks like to the reader. The reader uses the proposals to choose an answer. It refers back to the original marks for a quotation. Feeding the raw crops into the glyph input directly skips the proposal. On the [project note](../visual-desk/camera/page.png) this changed the first answer from **147** to **unknown**.

| First eighteen positions | Preserved pixels |
| --- | --- |
| Crops | ![Original crops](example/crops.png) |
| Proposed reading | ![Proposed marks](example/proposal.png) |
| Answer with raw crops | ![Raw control](example/raw-control.png) |
| Answer with both streams | ![Reopened answer](../visual-desk/camera/ask0/answer.png) |

An EQR contains both layers as independent EQG streams of equal length. It stores neither inferred text nor predictions about the next question. The positions are the same. The new page is a contact sheet, so rectangles are expressed in its coordinates. The original page geometry, background and optical confidence are lost. Two layers can be supplied independently. A checksum detects damage but cannot tell whether a proposed reading is correct. [What an exact replay must preserve](law.md)

## Reopening real reports

We reopened all 13 report pages from the [previous experiment](../visual-desk/reports-result.md). The input was the uncropped second page of the report and a separate picture of the question. Each page was captured once. We prepared both question files independently. For each control with one page layer the question was the same proposed sequence. The comparison covers 26 requests, including the original misses. There is no new held score.

| Inputs | Same reply | Positions | Probability | Citation ink | Exact | Aligned | Exact + located | Twice | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two pictures | 26 | 26 | 26 | 26 | 9 | 19 | 9 | 1 | 0 |
| Both layers | 26 | 26 | 26 | 26 | 9 | 19 | 9 | 1 | 0 |
| Raw page | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Proposed page | 26 | 26 | 26 | 0 | 9 | 19 | 0 | 0 | 0 |

The four columns after Inputs compare the returned EQG and answer pictures, selected indices including support, model probability, and raw quoted marks with the original picture run. Exact compares the readback with the reference. Aligned compares positions in original index order, even when only the proposal was supplied. Exact + located additionally requires the original page marks and the original 80% two-way location rule. Twice counts reports where both questions meet those conditions. Errors are unserved requests.

The proposal alone reproduced the answers and indices. It could not supply the original marks at those indices. With only the raw page crops the reader reproduced none of the 26 answers. These two controls took 29.54 and 515.57 seconds respectively in one pass each. A position and the image at that position carry different information.

| Pass | Pictures, s | Paired, s | Ratio |
| --- | ---: | ---: | ---: |
| 1 | 69.388 | 46.063 | 1.51× |
| 2 | 66.331 | 48.089 | 1.38× |

Both columns include one complete warm call through the public Python interface, from input bytes to the result and glyph packets, for each question. The second pass reversed the order. The ratio divides the two totals on each pass. Reading a file from disk and storing the result are outside the clock. Restoring the model took 4.666 s. Creating the pairs took 15.364 s across all reports and questions. Reopening changed no model parameters.

| Inputs | Files | PNG bytes | Paired bytes |
| --- | ---: | ---: | ---: |
| Pages | 13 | 4,480,756 | 6,676,630 |
| Questions | 26 | 136,588 | 304,333 |

The pages held 39,002 positions. Proposals differed from the raw marks at 38,799 of these. The questions added 1,311 positions. Together the pairs required 6.98 MB, up from 4.62 MB of input PNGs. This trade buys faster repeat questions on the saved sequences. The clock comparison excludes the one-time preparation and does not predict the speed of a new camera on different hardware.

## The local application

[Desktop](example/desktop.png) · [Phone viewport](example/phone.png) · [Follow-up](example/desktop-follow.png) · [Phone follow-up](example/phone-follow.png)

We checked the four original questions about our receipt study, including the fourth with the preceding question supplied. We used the same publicly visible note as the earlier demonstration. The local browser exported a page and two separate questions and reopened that page twice. A follow-up kept the page in the browser and used an image of the new question. We ran each sequence at both viewport sizes and checked the standalone HTML export offline. The browser and Python must write identical EQR bytes.

A changed, unlabelled mark travelled through a question file and back out. Replacing the page proposal with the original marks reproduced the raw-only result, with a valid checksum. Corrupting the checksum instead caused a refusal to open the file. The first published question also ran in a fresh installed process in 9.646 s.

For repeated questions about a screenshot, save both views. For a quotation to use as the input of another reading, save its EQG. Neither operation corrects a misreading. Always compare an important answer against the original.

[Replay](replay.json) · [Per-request digests](records.json) · [Counts and clocks](comparison.json) · [CLI and example](example.json) · [Browser](browser.json) · [Original checkout](https://github.com/lachlanchen/EquiSymbol/tree/e1498e3b07f490abb353dba9f520ce6a4aed063b) · [Release](release.json)
