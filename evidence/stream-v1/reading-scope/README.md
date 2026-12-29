# How much could better passage selection recover?

The [native continuation writer](../reading-on/) recovered three first answers on 512 additional development questions. Only two targets were present as an exact run in the selected passages. A new search could make 76 more available while leaving the writer's 224-cell field unchanged.

| Visible to the reader | Earlier, first of 571 | Earlier, any of 571 | Further, first of 512 | Further, any of 512 |
|---|---:|---:|---:|---:|
| Passage returned by the original search | 177 | 192 | 2 | 10 |
| Best possible original search window | 234 | 286 | 76 | 126 |
| Best possible window after extending the search | 234 | 287 | 78 | 128 |
| Any uncut paragraph | 236 | 293 | 87 | 136 |
| Rearrange arbitrary marks from the chosen passage and question | 271 | 294 | 20 | 48 |
| Rearrange arbitrary marks from all paragraphs and question | 488 | 517 | 344 | 383 |

The first four rows require a continuous occurrence in the page. Each upper bound grants a reader access to the answer for the purpose of measuring possibility. The last two allow repeats and ignore order. The correction sometimes requires **writing**. Even the collection of every mark in every paragraph lacks a required shape in 168 of 512 further cases. Alternative wording can still express a valid answer.

[DuReader](https://aclanthology.org/W18-2605/) supplies multiple documents per question. This check reopens their original addresses in the development release. The original search considered at most 12 paragraphs per document truncated to 1,024 characters. The expanded search yielded 10,851 windows on the earlier panel and 16,955 on the further panel after omitting 34 and 47 unprintable windows. In full paragraphs an unprintable character breaks a continuous run. The two panels have different selection criteria. Pooling them would obscure the earlier preference for answers with source coverage.

The improvement in available evidence clears the [planned threshold](protocol.md) for learning a passage selector. These counts place a limit on exact copying. They do not measure a trained search algorithm or the truth of a free response.

[Counts and independent checks](result.json) · [Implementation](../../../research/reading_scope/count.py)
