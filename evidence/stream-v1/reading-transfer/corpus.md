# Two questions about one pictured passage

The [screening protocol](protocol.md) retained 247,073 new requests, 232,887 in English and 14,186 in Chinese. After removing 37 repeated requests from the older sources, the combined corpus has **335,002 questions on 244,454 pages**. A page here is a particular training window in glyph coordinates. One original article can contribute several pages. All counts below are for training.

| Training collection | Examined | Retained | Questions in pairs |
| --- | ---: | ---: | ---: |
| SQuAD | 57,820 | 57,784 | 48,606 |
| CMRC | 9,608 | 9,608 | 8,088 |
| DRCD | 20,538 | 20,537 | 15,564 |
| NewsQA | 74,160 | 70,116 | 4,630 |
| Natural Questions, short answers | 104,071 | 95,757 | 9,198 |
| HotpotQA | 72,928 | 59,946 | 4,078 |
| AdversarialQA | 30,000 | 7,068 | 1,482 |
| DuReader | 14,520 | 14,186 | 38 |

A total of 29,544 pages admitted at least one pair of distinct questions with disjoint answer locations. The fixed matching selected 45,842 pairs. The other 243,318 requests still contribute to the ordinary reading loss. Pairing is sparse in DuReader. The 38 paired questions from that collection support little inference about a change in its own behavior. Many candidate contexts were cropped at training time. Evaluation on whole printed pages uses the separate development panel.

The [population record](population.json) gives the screening counts, including 21,708 rejected AdversarialQA items sharing passages with earlier training sources. The [optical record](geometry.json) binds 11,190 distinct glyphs, 243,335,268 occupied cells, 471,492 acceptable intervals and both training orders. Data preparation and packing took one CPU each in succession with no swap. The [matched comparison](training.md) can use the same weights, batches and number of steps to test whether rewarding the correct assignment of two answers helps the reader respond to the question.
