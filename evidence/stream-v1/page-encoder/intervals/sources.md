# How many independent reading questions remain?

**The primary document requirement fails.** Baidu's DuReader Robust development release gives the same empty title to all 1,417 paragraphs. Applying the [original document rule](source-plan.md) leaves [one component](sources.json). The selected observation in that component also fails the exposure screen. No document-level superiority claim is possible under the [registered criterion](protocol.md).

The [separate paragraph and bilingual analyses](additional.md) were specified after the document census and before fitting either new model. All individual records, images, predictions and locations stay private. The Baidu materials are for noncommercial research. Only aggregate counts, method descriptions and checksums appear here.

## Paragraphs, repeated questions and long matches

There were 1,379 components under the paragraph rule. Of the 1,417 candidates, 10 exceeded 960 cells in question plus passage, one failed rendering and 37 duplicated a selected component. The [1,369 selections](additional.json) include the earlier single example. None of the 1,892 supplied nonempty answer offsets on the selected rows was usable as a verified start. We enumerated every literal occurrence with two glyph boundaries, through width 96, merging coincident addresses. This gives 2,892 legal places. A repeated wording at several places can earn credit at any of them. Exact overlap with one of these locations does not establish which occurrence the author intended.

We found possible earlier exposure or insufficient text for screening in **1,079 of 1,369** selected paragraphs. Each criterion was checked on the original and a reciprocal character substitution. A paragraph can appear in more than one row.

| Screen | Flagged paragraphs |
|---|---:|
| 47-character match in the language corpora | 59 |
| Fewer than 47 retained passage characters | 1 |
| DuReader Robust training material | 143 |
| Historical Baidu search training | 590 |
| Historical Baidu Zhidao training | 598 |
| Historical Baidu Zhidao validation | 2 |
| All remaining checks | 0 |

The [direct scan](language.json) covered 9,258,002 records with 14,692,328,578 source characters in 13 collections. It compared 11,427,946,190 normalized windows. A [separate traversal](recount.json) recovered the same flags on all 2,738 readings with 13 positive controls. The [full comparison](overlap.json) includes question, passage, substring and earlier family matches. Its [independent check](screen-audit.json) reproduced all 202,612 binary results (1,369 × 2 × 74). The remaining 290 examples passed these tests. Distinct paragraphs need not come from distinct articles, and short matches, paraphrases and exposure elsewhere are possible.

## Paired translations

The count in [both languages](additional.json) starts at 1,190 corresponding questions on 240 paragraphs from 48 XQuAD articles. English loses 332 to length and eight to lack of a legal location. Chinese loses ten to length. All 48 articles remain represented in each language. The 850 eligible English questions have 850 Chinese partners. English includes 184 paragraphs, Chinese 239. This common denominator selects especially short pages. The complete available Chinese comparison has 1,180 questions. XQuAD has appeared in historical evaluations.

The other 903 questions use the separately [reserved MLQA articles](../glance/sources.md). The [input check](preflight.json) accounts for 4,302 intact questions, each with an erased-question control. The six readers will return a total of 51,624 answers and compare 1,487,228,220 legal intervals. These counts describe the planned comparison. They measure neither accuracy nor speed. See the [derivation](derivation.md), [training schedule](jobs.json) and [clock boundaries](timing.md).
