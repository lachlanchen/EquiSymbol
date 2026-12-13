# Can the reader give back a line that has no text encoding?

**On a supplied page it can.** Two networks of 131,778 parameters learned
where to begin and end a quotation. The reader with a channel comparing
the ink on the page with the ink in the question returned 338 of 340
fields, both in ordinary writing and after replacing a cell in each
value with a new RGBA drawing. For the latter, success required exact
dimensions and all original bytes in every cell. Those 338 visual
answers have no complete text equivalent in the reader's alphabet.
No alphabet expansion or OCR transcription was needed to return them.

**On its own it often opened no page.** The [previous title reader](../illustrated/address/)
located the right entry on 244 of 340 questions. It succeeded twice on
only 74 of 170 pages. The chosen system did not pass the [rule](plan.md)
for release. The native writer remains available separately.

## What was measured

The [source ledger](selection.json) records the next unused families in
each of eight collections, one English and one Chinese question per family.
There were 24 families each for Hanziyuan, Shuowen, Unihan, affixes, English
origins and parts, 16 for roots and 10 for books. The controlled questions
identified a source and a field. Each question used a new request pattern.
No target was in its question. Both page values had to be recovered to
earn a pair. Complete pages held up to 1,307 cells. Requested values ranged
up to 179 cells. The supplied-page control received the same entries and
their exact titles and could write up to 112 actions. Its instruction was
also to return the value alone. A plausible paraphrase could fail this
test. This measures quotation, not understanding the history of a word.

Each table cell gives exact replies out of 340, then complete pairs out
of 170. Ordinary replies use normalized text. Scoring exact bytes and
scoring visual identities are separate checks in the [results](result.json).
Exchanged means the two values have traded places under the same
headings. Donor means a different record with the original target still
required. The marked condition requires all the original and changed
pixels. Controls on altered pages use both extractors.

| Page | Native writer | Learned endpoints | Endpoints with visual matches |
|---|---:|---:|---:|
| Supplied | 149 / 21 | 319 / 150 | 338 / 168 |
| Selected by title | 110 / 11 | 226 / 65 | 242 / 74 |
| Exchanged | — | 307 / 140 | 330 / 160 |
| Marked | — | 313 / 145 | 338 / 168 |
| Donor | — | 66 / 0 | 66 / 0 |

The [predeclared choice](choice.json) used family-separated calibration
loss, which favored the reader **without** explicit match features
(0.000189 versus 0.000587 nats). Its supplied-page gain over the native
writer was 75.9 percentage points (95% paired family interval 68.2 to
82.9). With the independent title reader, the gain was 31.8 points
(24.1 to 39.4). Even the better observed reader remained below the
required autonomous majority. Neither test score replaces the selection.
The registered comparison of the two endpoint networks found an advantage
for matching pixels on supplied pages, 18 gains and no losses, or 10.6
points (5.9 to 15.3). This effect holds for this task and this pair
of fits. The difference between calibration and evaluation illustrates
the risk of nearly solved calibration prompts.

## Errors and cost

The first four misses in each condition, or all if fewer, were retained
locally. The two supplied-page misses with the match channel both
selected part of an English meaning field, including a label, instead
of the requested Chinese opening. The original title finder sometimes
chose a field name instead of the headword. Donor fields can agree
individually across entries. None agreed twice. Before any generation
a setup check found that the ordinary installed index was the training
copy. Both automatic arms ran against the same authenticated test index.
The first failed configuration supplied no responses.

[Training](training.md) used 543,610 examples from 254,776 families,
three passes per reader. There were 14,670 updates per model. Single
RTX 4090 D wall times were [228.3 s](blind.json) and
[220.0 s](match.json), with 1.59 GiB of allocated GPU memory in each
run. With the page prepared, median observed times were 7.15 and
7.10 ms versus 62.85 ms for the native writer. They include different
answer work, exclude the title search and refer to an already loaded
system. The endpoint network does not include the shared image layer,
title reader, source index or native control.

The [complete output receipts](freeze.json) precede the reference join.
The [second calculation](verification.json) checked 4,080 responses,
all 340 new markings and all 21 paired intervals from the frozen records.
Consult the [reader](../../../radial/stream_quotation.py), [output interface](../../../radial/stream_excerpt.py),
[grader](../../../research/grade_stream_quotation.py) and
[recount](../../../research/recount_stream_quotation.py). Questions,
source pages and reply streams are retained locally.
