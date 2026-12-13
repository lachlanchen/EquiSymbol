# Which word should the model look up?

On unfamiliar questions about a Chinese character, changing how a
visual reader learned word boundaries improved **73 to 108 complete
replies out of 128**. This is a gain of 27.34 percentage points over
the earlier visual reader (paired 95% interval 18.75 to 35.94).
The underlying illustrated writer stayed fixed. Spelling out the
title with the original language model earned 78. The new reader still
lost on a separate test of English lexical questions, so it missed
one of eight [conditions for replacing the default](plan.md).

| Requests or pairs | Spelled title | Earlier visual | Varied phrasing |
|---|---:|---:|---:|
| Typed, complete character reply, English / 64 | 47 | 56 | 56 |
| Typed, complete character reply, Chinese / 64 | 31 | 17 | 52 |
| Typed, complete with source wording / 128 | 76 | 72 | 106 |
| Drawn character, complete / 128 | 86 | 86 | 86 |
| Two competing characters, both addresses / 128 | 1 | 90 | 128 |
| English lexical title, English question / 64 | 45 | 18 | 26 |
| English lexical title, Chinese question / 64 | 63 | 63 | 64 |
| MS MARCO title / 128 | 99 | 52 | 126 |
| DuReader title / 13 | 13 | 12 | 12 |

A complete reply contains the correct character, an attested pronunciation
with tone, the two requested image rasters in order and an actual stop.
Matching source wording uses the earlier citation test. It does not verify
the historical account. The original reader and the two visual models can
all return a confident explanation for the wrong character. In the first
four illustrated families the drawing of 幽 led all three to 御. On a
previous drawing all three read 福 as 雇. The first new answer about 桑
includes an unrelated later borrowing alongside a pictographic analysis.
A lexical title hit measures localization alone. No search answers were
used. The 13 Chinese requests include four about Latin-letter titles.

The new reader made 38 mistakes on the 128 English lexical titles.
**All 38 selected too much**. In the first such case the question asks
where a word came from, and the selected title includes the word
“where”. The paired difference against spelling was −14.06 points
(−21.09 to −7.03). The corresponding MS MARCO difference was +21.09
points (+13.28 to +28.91). The search questions had a restricted form.
Generalization to one collection did not ensure transfer to the other.

## What changed

The [training mixture](training.md) supplied 1,243,724 requests from
254,622 families. The network still has 82,882 parameters and chooses
two ends of an observed glyph span. The [fit](ink.json) took 19,468
updates on one RTX 4090 D in about 172 seconds. The fourth epoch minimized
development loss. Across the full 1,423-call [release](freeze.json),
title selection alone took 73.36 s for spelling, 9.64 s for the previous
locator and 9.00 s for its successor. Identical page consultations reused
answers. The writing times cannot be compared unconditionally.

The selected families were excluded from this fit. Some words and
pages were available to earlier models. The new typed reader earned
52/65 on pages from the previous fit and 56/63 from development.
The [frozen selection](selection.json), [supervision](data.json) and
[input verification](verification.json) distinguish these sources.
A [checksum ordering error](order.md) stopped the first numerical pass.
The original questions, targets and predictions are preserved.
A separate [recount](recount.json) recovered 4,269 titles and pages,
1,542 written outputs, 1,536 illustrated judgments and 796 intervals.
These are paired draws over families, with no correction for the
number of comparisons. See the [complete results](result.json).

## Earlier questions revisited

Both old methods reproduced all 640 previous grade records. On that
reused sample the new locator earned 120/128 typed replies and 127/128
English titles. For the separate [quotation study](../../quotation/),
changing the locator raised correct page pairs from 74 to 110 out of
170, with matching exact paired quotations rising from 74 to 110.
The pixel-only quotation reader rose from 65 to 99. These old questions
had already exposed the problem. See the [new responses](quotation.json)
and [retrospective comparison](repeated.json). The two browser examples
are outside the counts. The new locator chose 水 correctly, but its page
was absent from this index.
