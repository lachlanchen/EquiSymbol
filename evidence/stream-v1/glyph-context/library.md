# Which books reached the visual reader?

The [fitted reader](pretrain.json) processed 4,194,304 windows from 13 collections, each with 768 positions. The [reconstructed draw](schedule-audit.json) covers the complete training partitions of both the reference library and the earlier book collection. Each supplied pages to all 256 blocks of 128 updates. Each selected window appears once in this pretraining run. The same source collection can appear in other experiments.

| Collection | Windows | Records | Characters | Boundary positions | Padding |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference library | 95,181 | 1,029,608 | 71,039,520 | 2,059,216 | 272 |
| Earlier books | 40,160 | 65,389 | 30,711,937 | 130,778 | 165 |

The [library inventory](../documents/library-check.json) includes 19,093 admitted entries, parts and passages from nine book sources. These include Ayto, the two Jin volumes on roots and affixes, five Chinese scans and the oracle-bone EPUB. Other contributions include 6,453 Hanziyuan records, 11,736 graph records from Hanziyuan, 23,346 lineage records, 360,233 English word histories, 350,005 English formation records and 4,121 affix records. The [selection rules](../library-plan.md) describe exclusions and uncertain readings. Counts are records, and a headword may have multiple records.

[The input layer](../../../research/stream_visual_pretraining.py) looks up visual features for printings of the glyphs in these records. Some are typed, others vary by face. The illustrated books contribute through the [transcriptions and labelled fields](../../../research/stream_library.py). The model did not see every original scan or ancient form in this run. The [independent document test](../document-reading/) evaluates reading a page from pixels.

The [audit](../../../research/glyph_context/coverage.py) authenticates the data receipts, training library index and byte stream, both book address tables, terminal weights and optimizer history. It uses the recorded counts, a fresh generator and the published seed to reconstruct the entire order and match its SHA-256. No per-sample hardware trace was recorded. The 602,881,961 hidden training probes measure restoration. They cannot establish that the reader knows the histories of these words.

With the local training material installed, run `python -m research.glyph_context.coverage` and compare stdout with `schedule-audit.json`.
