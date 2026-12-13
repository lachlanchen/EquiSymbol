# Locating the requested line in a bilingual reference work

The [paired question test](../shelf/answers/) found only one complete pair
in 40 test entries which the native author consulted correctly twice.
Replace the answer step for **exact quotation** with a learned probability
distribution over stretches of printed cells. Do not change free chat.
Two questions must select two values. No field dictionary, field labels as
metadata, answer dictionary, text parser, record lengths or candidate
answer list may be used to find a span. The reader may use physical line
structure and exact equality between displayed shapes. It sees glyphs from
the question and one page, with the original pixels available as output.
It must be able to point to an unlabelled cell.

## Fresh pages

Use the test index from the [previous study](../shelf/questions.md).
Keep its eligible fields, source filters, 80-token length limit and
non-overlap of the two values. Drop all earlier selected families and
retain the next 24 distinct families per source if possible, following the
original rank, group order and deduplication. Take smaller groups whole.
Require at least 96 distinct families across at least six source groups.
Record counts before training. Two requests per page, one in each language.
The title, section name and field name are present in the question.
Use several new wordings assigned in advance. No direct repeats of
these requests in the training data. The wording is controlled, not
sampled from users. Keep field values, prompts containing book material
and individual outputs private.

## Main comparison

Supply the same page to the native language model and to the span reader.
The native control receives its ordinary evidence prefix with the correct
literal title, then generates freely with 112 actions. No evidence
editing, retries, transcription correction or answer repair. Record
both-value success under the [previous normalization](../shelf/questions.md)
and, independently, exact bytes and exact pixels. For the span reader
require the complete nonempty selected span. A legal endpoint is its
stop. The main test is change in **both values exactly correct** between
these two systems on identical pages. Measure also a deployed query path
with an autonomously selected title and one exact lookup, including
misses in the denominator, with the same native writer as a control.
Use the title reader selected on development loss in the separate
[localization study](../illustrated/address/). Do not use its test outcome
to select that reader. Keep the first four mistakes in each setting for
private inspection.

## Source dependence

1. Exchange the two values in each original entry, preserving the prompts,
   headings, other cells and original wording. Measure both new answers
   against the exchanged targets. One value can have a different length.
2. For each of the two requested values independently replace its first
   non-space cell by a fresh, question-specific 32 by 32 RGBA mark. Include
   both perturbations in one copy of each page. The pixel generator is
   deterministic from a study domain and row number and cannot see the
   content. Keep the unmodified questions. The two expected spans change
   accordingly. Require exact reproduction of both complete visual spans
   including all four original channels. Check the two unlabelled cells
   do not occur on the original page and are distinct across the study.
3. As a negative control use the first cyclic donor within group, preferring
   identical named fields as before. Score against the original reference
   without removing accidental value matches. No title rerouting.
4. With a single fixed seed, compare a reader trained with local equality
   evidence between query and document cells to a matched reader without
   it. Select by held development objective before opening evaluation
   answers. Report both.

Use 10,000 PCG64(20270104) paired family draws with percentile intervals.
To offer the reader as an explicit quotation mode require a majority of
pairs on supplied pages and on the autonomous path, and a positive lower
limit on each gain against the matched native author. Also require a
positive lower limit for intact versus donor and an absolute majority on
both altered-page tests. Claim a benefit of visual equality features
only for a positive lower limit on the supplied-page contrast. If other
requirements fail, preserve the evidence and standalone reader without
changing the primary service. This is extractive reading from available
records, not independent discovery or open historical explanation.

## Scope

Fix the sampling and training schedule, parameters and selection before
learning. No optimizer may read the test store. One GPU job at a time,
up to two host cores, 14 GiB host, 18 GiB device and four hours per fit or
generation. Each preparation or audit uses one core, 6 GiB and two hours.
Disable swap. Preserve the original [failures](../shelf/answers/result.json)
and all local records.
