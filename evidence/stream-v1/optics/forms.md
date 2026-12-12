# Reading scanned English forms

Every [FUNSD](https://guillaumejaume.github.io/FUNSD/) test scan went through the [locked reader](../optical-lock.json) at full size. It received no text, answer coordinates, rotation or field labels. The 149 development scans supported design and training. None of the 50 test scans entered that process. The comparison uses two complete pipelines. Several parts of the visual layer changed, so this result cannot establish the benefit of any one change in isolation.

| Measure | [Earlier reader](../forms/testing-camera.json) | [Current reader](../forms/testing-steady.json) |
|---|---:|---:|
| Matched normalized words, of 8,726 | 1,343 | 5,114 |
| Words emitted | 5,187 | 8,836 |
| Correct words with overlapping row boxes | 1,243 | 5,014 |
| Word F1, mean over 50 pages | 20.43% | 59.53% |
| Word F1 against a different page | 4.69% | 11.83% |
| Within-field pair order, when both matches are unique | 2,355 / 2,357 | 23,233 / 23,329 |
| All field words uniquely located and ordered, of 2,239 | 227 | 1,074 |
| Same measure for multiword fields, of 1,440 | 126 | 620 |

Page-mean F1 increased 39.10 percentage points (95% paired interval 32.98 to 45.34). Median CPU time on the current model was 2.71 seconds per image after loading. Words are case-folded runs of letters or numbers after NFKC normalization. Counts match repeated words only up to their multiplicity. A spatial match needs a token with the same spelling in a predicted **row** overlapping the annotated word. Word geometry can be coarser than the labels.

Order is conditional on unique matches. A high value can coexist with entirely missed fields. In an additional retrospective check, every word of a field had to be uniquely associated in both directions and in the annotated order. This allows extra text between matched words. The system has no semantic field labels. The measurements do not establish accurate form filling.

The [independent calculation](forms-audit.json) checked every original image, both full responses, their character streams, the wrong-page assignments and all six intervals. It used [a sparse bipartite matcher](../../../research/verify_stream_forms.py) in place of the original augmenting-path implementation. Raw scans, transcriptions and field contents stay private. [Earlier process](camera.json) · [Current process](forms.json) · [Plan](../forms-plan.md) · [Source paper](https://arxiv.org/abs/1905.13538)
