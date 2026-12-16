# Recovering training word geometry

The [original data plan](protocol.md) identified a second set of training annotations. Its first shard contained 3,035 questions on 838 pages. Each of the 657,681 word records (counting repeated pages) has exactly the same two by two extent on a 1,000 by 1,000 grid. All 3,035 question IDs matched the high-resolution training release on question, document ID and page. Near-point labels do not locate the ends of the words. The additional shards of this transcription are unnecessary.

Before opening any validation cases, use the training image list and OCR word geometry from the [single-page research archive](https://huggingface.co/datasets/gamusa/docvqa-task1-spdocvqa/tree/95bfa56a06adffcd4175a15195491ae3c381fde9). The first training JSON identifies the set of pages. Read individual OCR members only for these pages, without extracting the mixed archive. Require agreement of document and page identity with the learning source. Keep word transcripts, crops, and any trained models using the collection private for non-commercial research. The evaluation inputs remain original scans and questions only. Never run an external OCR system at serving time. The high-resolution images, validation coverage, measures and controls are unchanged.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| Training list, `annotations/train_v1.0_withQT.json` | 11,565,103 | `43387cf83475e60577c0081336b410f39d29dfc454320ded0f85e5c93a9e6436` |
| OCR archive, `ocr/spdocvqa_ocr.tar.gz` | 62,947,099 | `a7bff42f316f7576e9c17afaeb7220df332757367f9c019e937b76459354fabe` |

The separate [image files](files.json) are unchanged. Only the first approximate annotation file, `words/train-00`, is used for the format audit. No approximate reading substitutes for an answer from the question authors.
