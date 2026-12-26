# When the model copies a page before looking it up

The same English page won 123 of 256 questions. On the dictionary, a single page won 57 of 128 questions. The model gave both correct answers on the intended page for **22 of 320 pairs**, down from **70** before including copied marks. This study failed the [registered decision](protocol.md). The browser retains the earlier search and the [conditional volume comparison](../reading-volumes/protocol.md) did not qualify.

The reader wrote separate copies of 320 photographed pages and 640 questions. Each emitted shape has an image digest. A page receives credit for consecutive runs of up to eight shapes found in the question. It scores more for a longer match, up to four times the single-mark weight, and for a match occurring on fewer pages. We maximised the sum over disjoint parts of the question and added a [visual rank term](../page-centering/). The projected page index, questions and final writer were unchanged. Neither the key nor a transcription of an answer was needed to select a page. See the [algorithm](../../../equisymbol/visual_dialogue/glyph_concordance.py) and [proof](theory.md).

## Finding the same page twice

| Library | Pages | Adjusted images | With single marks | With reversed runs | Copies alone | With ordered runs |
|---|---:|---:|---:|---:|---:|---:|
| English |128|42|40|2|17|19|
| Chinese |128|34|26|25|24|33|
| Entries |64|46|3|1|1|2|
| Total |320|122|69|28|42|54|

Ordered runs recovered ten pairs and lost 78 compared with the adjusted image search (−21.25 percentage points, paired 95% interval −25.63 to −16.56). They helped relative to reversal but lost to isolated marks by 4.69 points (−8.44 to −0.94). Across all three libraries, 44 individual queries were certified stable under any substitution of one copied question mark with the visual scores fixed. Stability concerns the selected page. It does not guarantee correctness.

## Answering from that page

| Library | Earlier | With copies | Hold identical inputs fixed | Correct page supplied |
|---|---:|---:|---:|---:|
| English |28|13|13|68|
| Chinese |9|8|8|32|
| Entries |33|1|1|45|
| Total |70|22|22|145|

We required both complete replies as well as both decisions to open the right page. The 640 new responses gained three pairs and lost 51 (−15.00 points, −18.75 to −11.25). In 272 individual requests both images stayed unchanged. Four resulting answer packets differed. Retaining the earlier answer in every unchanged case left the paired score at 22. The answer model saw the actual original page and question, never the copies as a substitute.

## Memory and time

The 960 copies closed naturally after 67,304 decisions and contained 202,177 glyphs. Copying cost 575.3 seconds, including model setup. The recorded whole-board interval was 133.75 kJ. The answers took another 202.7 seconds with 50.03 kJ measured. The peak tensor allocations were 17.40 and 17.58 GiB respectively, both on a single RTX 4090 D. These are additional costs on top of the [fitted image index](../page-search/).

The [compact index](index.md) represented 131,447 page marks in 792,724 bytes of arrays and glyph addresses. We checked each of 547,920 query intervals against the inverted file. The compact index preserved every score, winning address and path for full and single-mark searches. The other two controls were checked on the original index. Peak process memory in five alternating one-core trials fell from 267.5 to 121.7 MB at the median. Building the index took 0.033 instead of 0.491 seconds. Looking up all 640 questions took 57.69 instead of 2.12 seconds. The space saving carries a large running cost in this implementation.

A diagnostic after scoring found a common eight-mark run in 246 English questions. An exact run can be familiar in the questions yet scarce in the answer volume. The [next comparison](../question-likelihood/) estimates that distinction using training questions. No search decision here uses the frequency of a run across evaluation questions.

[Source](../../../research/glyph_concordance/) · [Copies](notes.json) · [Physical readback](channels.json) · [All four rankings](rank.json) · [New writing](write.json) · [Freeze](sealed.json) · [Decision](result.json) · [Independent count](recount.json) · [Memory and timing](compact.json)
