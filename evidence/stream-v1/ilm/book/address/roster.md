# English headings with bracketed date marks

The [enrollment](sources.md) identified 4,761 qualifying printed entries on 549 physical pages of John Ayto's *Word Origins*. It exceeded the minimum in every split. No heading occurred twice under this rule. The full [roster](sources.json) omits words and page pixels. The [code](../../../../../research/ilm_book_addresses.py) needs the local edition. Code frequencies in the roster describe what appears in print.

| Partition | Pages | Questions | Other queries on the same page | Pages with different codes |
| --- | ---: | ---: | ---: | ---: |
| Training | 484 | 4,188 | 4,185 | 481 |
| Development | 32 | 281 | 281 | 32 |
| Test | 33 | 292 | 292 | 33 |

The original page numbers and image bytes agree with all 65 earlier development and test renderings. Of pages 15 to 564, one page outside the training split was absent from the earlier roster. The word and label rectangles were prepared separately from inference requests. The first and last training records on pages 15 and 564 passed direct inspection of the original print. An additional check on page 107 confirmed that the unusual code `[31]` is visible in the book. We retained it as printed. The study tests whether a reader can reproduce this label. It provides no evidence for that historical date.

All questions refer to individual entries. A held-out heading may occur in body text or earlier training outside this task. The [comparison](protocol.md) measures return of the original heading and date marks on a familiar layout. Preparing the roster took 46.6 seconds on one CPU with a peak of 107,663,360 bytes in the resource group and no swap.
