# Reading a second hand

[Source plan](materials.md) · [NCCU inventory](cursive.json) · [SQL and image check](nccu_check.json) · [External inventory](external.json)

The [NCCU collection](https://github.com/nccuviplab/CursiveChineseCalligraphyDataset/tree/91595954ff16a0a9a3e522d7ed7e3f38d22c24c1) contains 25,590 original training files and 630,302 files identified by the authors as augmented. Only originals enter this study. The official validation and test files are reserved. A suffix on a training folder distinguishes variants of the same character. All variants of a character share a partition here.

| Official part | Original images | Retained | Characters | At least two recordings |
|---|---:|---:|---:|---:|
| Training | 25,590 | 19,827 | 4,128 | 2,933 |
| Validation | 7,724 | 839 | 401 | 200 |
| Test | 9,548 | 857 | 341 | 227 |

Each JPEG is a 96 × 96 grayscale crop. The model sees a normalized 48 × 48 mask and keeps the original for display. Across the 42,862 crops, 526 distinct masks have conflicting labels. Training shares 138 masks with validation and 144 with test before exclusions. All such cases were excluded. For remaining cases a hash of the first character in the folder name allocates the class in the ratio 8:1:1. Only files in the corresponding official part are eligible. Duplicates of the same mask are counted once. A separate SQL query recovered the same 21,523 admitted indices. A second JPEG decoder and visual inspection checked the first two admitted recordings of each of the first four repeated characters per split. The 24 original and normalized images retained their orientation and strokes, including separated marks. The collection does not establish writer independence.

NCCU's [original MIT notice](NCCU-LICENSE.txt) accompanies this study. No calligraphy image is distributed here.

## External resource

At the [pinned JieZi release](https://huggingface.co/datasets/Ran0/JieZi/tree/af8833b93a46a87a0360e88caf5df45e7c2dc7fc), the manifest lists 132,544 image files with 128,748 different Git LFS content hashes. The 505,867 question records reference **84,776** of the files. Seven script labels and nine tasks are present. Among linked files, 336 content hashes have more than one character label. For 54 records the character field includes a trailing zero-width non-joiner. Their spelling is retained. Assuming a single Unicode scalar per drawing fails on these records.

Of 46,700 headword responses, 46,694 match the character field after trimming. Of 46,620 script responses, 46,156 match the script field. A character or script label is not automatically the full answer. There are 2,722 character strings in common with the eligible NCCU training file labels and zero exact file hashes in common. Other training collections still need their own overlap checks.

This inventory verifies the question file and image addresses. Image decoding and external assessment require a separate sample. No model learns from this resource. The external collection is [CC BY-NC-ND 4.0](https://huggingface.co/datasets/Ran0/JieZi/blob/af8833b93a46a87a0360e88caf5df45e7c2dc7fc/README.md). All wording, images and individual annotations remain private.
