# A stream can contain typing and original drawings

[Use the local desk](interface.md) · [Experiment](protocol.md) · [Training](method.md) · [Why conserve probability?](conservation.md) · [Results](result.json) · [Browser records](local.json)

A question about 水 asked for an oracle form, the reading in type, then a seal form. The reader found the entry from the pictured question. It returned the two original images with the Mandarin reading between them. A second question asked for the reverse order. The reader reversed the drawings and retained the reading. The writer chose every action through the stop. These are two of eight familiar examples in a browser. **On 地, the edition lacked an oracle form. The writer substituted a bronze form.** Always check the displayed source, especially when a stage may be missing.

## How often did both arrangements work?

On 64 additional character families and 64 English families we asked two questions in each language, plus one writing-only and one quotation-only control per family. For a character, reverse the two drawings around a typed field. For a word, switch which of two fields is quoted and which is typed. Credit requires the correct page, exact original ink, exact typed content, correct order and a natural stop. The unit below is one family in one language. The two languages share a family in the uncertainty calculation.

| Collection | Split, from question | Flat, from question | Split, given page | Flat, given page | Split − Flat, from question (95% interval) |
|---|---:|---:|---:|---:|---:|
| Characters | 59/128 | 57/128 | 101/128 | 99/128 | +1.6 [−1.6, +4.7] percentage points |
| English entries | 31/128 | 32/128 | 35/128 | 35/128 | −0.8 [−6.3, +4.7] percentage points |

Split divides the probability of a numbered choice between writing its digit and emitting the original image. Flat gives both choices their own weight and normalizes the whole alphabet together. Both reuse unassigned addresses beyond legal UTF-8 bytes. No interval establishes an advantage of Split. Both pass the single-mode controls. Neither reaches the required half in both collections. Mixed writing remains experimental.

## Why the two collections differ

Split answered 146/256 individual mixed requests for characters. A missing or incorrect page explains 88 of 110 errors. Supplying the right page raised the count to 220. For English the corresponding figures are 120 and 128. Of 136 end-to-end failures, 13 had no page, 49 used the wrong arrangement of typing and quotation, and 74 had different content. All 482 mixed responses on opened pages stopped. The [standalone quotation reader](../visual-library/) faces a different task. A whole original field can be reproduced with one choice there.

## Cost and limits

An RTX 4090 D ran both continuations sequentially. Starting from the same terminal [book update](../visual-library/fit.json), each trained 6,227,969 values in 768 steps on 12,288 photographed requests. The shared backbone has 2,127,532,032 parameters. Split took 1,085 training seconds and Flat 1,077. Both peaked at about 7.95 GiB of allocated device memory. The two monitored board intervals consumed approximately 311 and 310 kJ, including other activity on that device. The [combined check](../visual-dialogue/reader.json) held both book updates in memory for 2,140,002,126 learned values in total. It verified that returning from a book to an earlier conversation preserved its original glyph and PNG bytes across browser tabs. The default conversation used the frozen backbone because neither general update passed all retention criteria.

The [shared title record](output_head.json), [Split](output_split.json) and [Flat](output_flat.json) releases precede the [joint freeze](freeze.json). The corpora, weights and raw private book records are local. This comparison measures instruction following and quotation from a visible source. It does not establish historical interpretation or open conversation quality.
