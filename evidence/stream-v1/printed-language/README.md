# Complete answers and Chinese prose from one printed page

[Design](protocol.md) · [Original sources](data.json) · [Output checks](sealed.json) · [Masked reading](review.json) · [Score](result.json) · [Recount](recount.json)

Three fitted readers each continued 5 of 12 book openings coherently, compared with 1 for the original reader. Each answered both questions for only 2 of 16 passages. None answered a single question exactly on the fixed-cell pages. **No reader met all the original requirements.**

## What counted

All four readers used Qwen3-VL-8B-Instruct and the same English instruction. An image supplied the passage and either the question or the book prefix. No transcription or candidate answer was provided. The writer advances by reading the physical marks it painted. The earlier [continuation-only experiment](https://github.com/lachlanchen/ImagizedLanguageModel/blob/main/references/visual_continuation_learning_result.md) used a different model, action vocabulary and instruction regime.

Each of 16 passages had two questions. Exact requires a stopped, readable, complete answer within both 128-character and 128-decision limits after removing whitespace. Both counts passages with both answers correct. Clear counts legible replies even if wrong. Kept counts the eight earlier exact responses with proportional type and the two earlier exact responses on fixed cells. The fixed score has the same 32 questions.

| Reader | Exact | Both | Clear | Kept | Fixed | Kept (fixed) | Book 128 | Book 640 | Book stops | Book clear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 12 | 2 | 32 | 7 | 0 | 0 | 1 | 1 | 9 | 12 |
| Ink | 8 | 2 | 32 | 6 | 0 | 0 | 4 | 5 | 12 | 12 |
| Plane | 8 | 2 | 32 | 6 | 0 | 0 | 5 | 5 | 9 | 12 |
| Detail | 9 | 2 | 32 | 7 | 0 | 0 | 2 | 5 | 7 | 11 |

For 12 book openings from two works, a single model reviewer familiar with the project saw 47 distinct pairs of original prompt and reply images in shuffled order. The reviewer knew the criteria, saw no writer identities, and saw no reference endings. A shared display received one reading with stopping tested separately. Prior content familiarity is unknown. Coherence required readable new material that followed the opening. Shifts of character without explanation, repeated strings and uncertain readings received no credit. The two columns use the same intact generation with both limits set to 128 or 640. Even a brief answer can count. These are judgements about continuation, with no claim to recover the lost wording.

| Reader | No Q | No page | Fixed no Q | Fixed no page | Gap | Blank book stops | Blank book clear | All criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 0 | 0 | 12 | 12 | 12 | Fail |
| Ink | 0 | 0 | 0 | 0 | 8 | 12 | 12 | Fail |
| Plane | 0 | 0 | 0 | 0 | 8 | 12 | 12 | Fail |
| Detail | 0 | 0 | 0 | 0 | 9 | 12 | 12 | Fail |

No Q and No page count exact replies to the two erasures on each layout. Gap subtracts the larger proportional erasure count from the intact count. No blank-prefix continuation could receive coherence credit. The [earlier criteria](protocol.md) must hold together. All source groups have prior project exposure.

Seven of the 16 passage strings and seven of the 32 answer strings matched complete fields in the 32,768 training requests after normalization. No complete question, book prefix or continuation did. The inherited pretraining overlap is unknown. The subsequent tests use [recent Chinese reports](../recent-reading/protocol.md) and [other books](../book-continuation/protocol.md). None of these four readers qualified for confirmation here.

## One GPU per reader

| Reader | Decisions | Cells | No stop | Over cell limit | Writing s | Wall s | Peak GiB | Board kJ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 8567 | 13880 | 14 | 11 | 264.5 | 296.8 | 16.65 | 67.57 |
| Ink | 1838 | 2895 | 1 | 1 | 87.9 | 123.0 | 16.7 | 24.36 |
| Plane | 3715 | 4499 | 5 | 3 | 141.8 | 220.2 | 16.65 | 40.31 |
| Detail | 5947 | 7524 | 7 | 1 | 196.0 | 228.6 | 16.67 | 50.88 |

Costs include comparing all 216 requests per reader, including the erasures. The process totals include verification and loading. Energy is the change at the entire board. Peak refers to GPU memory allocated by the framework. Training is excluded. See [Original](write-original.json), [Ink](write-ink.json), [Plane](write-plane.json) and [Detail](write-detail.json) for separate costs and dependencies.

The [second implementation](../../../research/printed_language/recount.py) shares the glyph decoder, sources and votes. It replays all 864 outputs and checks the totals, thresholds and 42 paired intervals. The underlying texts, original pages, replies and individual readings are held locally.
