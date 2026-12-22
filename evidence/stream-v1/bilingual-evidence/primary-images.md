# Primary JPEGs in the EST-VQA training release

[Edition](edition.md) · [Source loader](../../../research/bilingual_evidence/source.py) · [Regression test](../../../tests/test_bilingual_evidence.py)

The first projection of the [published files](https://github.com/xinke-wang/EST-VQA) ended during training-image import, after passing all 4,000 test images through the question-only path. The single-frame guard rejected a JPEG whose metadata advertises two pictures. No training, prediction or reading of test answers took place. The failed process used 156.4 CPU seconds and about 4.8 GiB peak host memory.

We checked the image headers across both archives before proceeding. Pillow 10.4 identifies 17,045 training members as single JPEGs and two as MPO files with two advertised frames. The additional frame of the former fails with missing data and that of the latter fails the JPEG header check. Every test member is a single JPEG.

| Training member | Stored width × height | SHA-256 of primary RGB bytes in row order |
|---|---:|---|
| 012381.jpg | 2592 × 3888 | `997e066e099400a23c0e959e68566260e98153280bd88856d3a8f3db28e735c1` |
| 017151.jpg | 4608 × 3456 | `b09d87e57c3da7dc19b0b840d90599ca155b52703b13a5bf1c948815093cb432` |

Pillow and OpenCV 4.11 independently decoded the primary JPEG of each member. The two RGB byte arrays agreed in full for each photograph. Both have default orientation. For MPO we use this full primary image alone and require its complete decode. The remaining format and size checks are unchanged. This keeps the source, its dimensions and all its questions in the existing projection. We count each primary once. The regression test omits an advertised auxiliary frame and checks parity with the intact primary, while rejecting animated GIFs.
