# Reading and writing through a wider alphabet

[Protocol](protocol.md) · [Predictions](emit.json) · [Ink replay](reopen.json) · [Paired comparisons](grade.json) · [Independent check](check.json) · [Padding audit](padding.json)

The wider alphabet raised full matches from **10 to 16 out of 256** Taiwan Chinese questions in each view. Seven answers improved and one deteriorated. Allowing the wider reader alone gave 14, and the wider writer alone gave 12 on typed input and 11 on print. Only two of the 16 whole replies in each view used a new glyph. An increase in the number of ways to spell a correct answer leaves the harder problem of knowing which answer to give.

The study reuses [the 256 groups of short questions](../direct-questions/) from [MKQA](https://aclanthology.org/2021.tacl-1.82/), with English (EN), mainland (SC) and Taiwan (TC) Chinese versions and a single bilingual fit. We tested the original and [expanded](../full-script/geometry.md) inventories on each side of that fit. Read expands the input only, Write expands output and its feedback, and Both expands both. We verified all 121,607 inherited embedding rows. The writing vocabulary grew from 120,909 to 123,015 actions, including 1,834 additional individual marks. The 2,106 rows of width 2,560 carry 5,391,360 values inherited or averaged from the pretrained model. We did no further training.

## What could be read or written

| Language | Field | Old gaps | Missing marks | New gaps | Missing marks | Fields restored |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| EN | Typed | 0 | 0 | 0 | 0 | 0 |
| EN | Print | 0 | 0 | 0 | 0 | 0 |
| SC | Typed | 0 | 0 | 0 | 0 | 0 |
| SC | Print | 1 | 1 | 1 | 1 | 0 |
| TC | Typed | 208 | 411 | 45 | 45 | 163 |
| TC | Print | 191 | 369 | 0 | 0 | 191 |

A gap is a question with at least one unavailable glyph. The new inventory covered every mark in the camera's proposed Taiwan reading. A misread mark can still have an address. Typed input retained 45 missing marks. Both systems saw the same saved packets.

| Language | Old | New | Added | Old strings | New strings | All strings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EN | 256 | 256 | 0 | 1385 | 1385 | 1389 |
| SC | 254 | 256 | 2 | 761 | 769 | 771 |
| TC | 187 | 253 | 66 | 617 | 754 | 763 |

The first three counts concern questions with at least one fully writable reference spelling. The last three count distinct nonempty reference spellings within each question, after NFC and space normalization. This describes a vocabulary, independent of the answer scores. Several spellings can give the same normalized answer.

## Whole answers

| Language | Field | Mode | Whole | Mention | Stop | F1 | In gaps | Changed | New form | New whole |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EN | Typed | Original | 58 | 66 | 256 | 0.323 | 0 | 0 | 0 | 0 |
| EN | Typed | Read | 57 | 65 | 255 | 0.323 | 0 | 11 | 0 | 0 |
| EN | Typed | Write | 58 | 66 | 256 | 0.323 | 0 | 0 | 0 | 0 |
| EN | Typed | Both | 57 | 65 | 255 | 0.323 | 0 | 11 | 0 | 0 |
| EN | Print | Original | 58 | 66 | 256 | 0.323 | 0 | 0 | 0 | 0 |
| EN | Print | Read | 57 | 65 | 255 | 0.323 | 0 | 11 | 0 | 0 |
| EN | Print | Write | 58 | 66 | 256 | 0.323 | 0 | 0 | 0 | 0 |
| EN | Print | Both | 57 | 65 | 255 | 0.323 | 0 | 11 | 0 | 0 |
| SC | Typed | Original | 26 | 33 | 256 | 0.223 | 0 | 0 | 0 | 0 |
| SC | Typed | Read | 26 | 32 | 256 | 0.218 | 0 | 5 | 0 | 0 |
| SC | Typed | Write | 26 | 33 | 256 | 0.223 | 0 | 0 | 0 | 0 |
| SC | Typed | Both | 26 | 32 | 256 | 0.218 | 0 | 5 | 0 | 0 |
| SC | Print | Original | 26 | 32 | 256 | 0.226 | 0 | 0 | 0 | 0 |
| SC | Print | Read | 26 | 31 | 256 | 0.222 | 0 | 5 | 0 | 0 |
| SC | Print | Write | 26 | 32 | 256 | 0.226 | 0 | 0 | 0 | 0 |
| SC | Print | Both | 26 | 31 | 256 | 0.222 | 0 | 5 | 0 | 0 |
| TC | Typed | Original | 10 | 16 | 252 | 0.135 | 6 | 0 | 0 | 0 |
| TC | Typed | Read | 14 | 21 | 256 | 0.170 | 10 | 145 | 0 | 0 |
| TC | Typed | Write | 12 | 18 | 252 | 0.141 | 8 | 10 | 10 | 2 |
| TC | Typed | Both | 16 | 23 | 256 | 0.178 | 12 | 152 | 17 | 2 |
| TC | Print | Original | 10 | 16 | 251 | 0.140 | 6 | 0 | 0 | 0 |
| TC | Print | Read | 14 | 20 | 256 | 0.173 | 10 | 143 | 0 | 0 |
| TC | Print | Write | 11 | 17 | 251 | 0.144 | 6 | 7 | 7 | 1 |
| TC | Print | Both | 16 | 22 | 256 | 0.180 | 11 | 149 | 17 | 2 |

Each row covers 256 questions. Whole requires a natural end and equality to one normalized accepted alias. Mention allows an alias within a longer stopped reply. In gaps counts whole hits among the questions with missing marks originally. Changed counts a change in the answer surface or stop from Original. New form counts replies using any added glyph. New whole counts successes among them.

| Language | Field | Comparison | Positive | Negative | Points | Lower | Upper |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| EN | Typed | Both − Original | 0 | 1 | -0.39 | -1.17 | 0.00 |
| EN | Print | Both − Original | 0 | 1 | -0.39 | -1.17 | 0.00 |
| SC | Typed | Both − Original | 0 | 0 | 0.00 | 0.00 | 0.00 |
| SC | Print | Both − Original | 0 | 0 | 0.00 | 0.00 | 0.00 |
| TC | Typed | Both − Original | 7 | 1 | 2.34 | 0.39 | 4.69 |
| TC | Typed | Read − Original | 5 | 1 | 1.56 | 0.00 | 3.52 |
| TC | Typed | Both − Read | 2 | 0 | 0.78 | 0.00 | 1.95 |
| TC | Typed | Write − Original | 2 | 0 | 0.78 | 0.00 | 1.95 |
| TC | Typed | Both − Write | 5 | 1 | 1.56 | 0.00 | 3.52 |
| TC | Typed | Interaction | 0 | 0 | 0.00 | 0.00 | 0.00 |
| TC | Print | Both − Original | 7 | 1 | 2.34 | 0.39 | 4.69 |
| TC | Print | Read − Original | 5 | 1 | 1.56 | 0.00 | 3.52 |
| TC | Print | Both − Read | 2 | 0 | 0.78 | 0.00 | 1.95 |
| TC | Print | Write − Original | 1 | 0 | 0.39 | 0.00 | 1.17 |
| TC | Print | Both − Write | 6 | 1 | 1.95 | 0.00 | 3.92 |
| TC | Print | Interaction | 1 | 0 | 0.39 | 0.00 | 1.17 |

Paired differences and 95% percentile intervals use 10,000 draws of the 256 underlying groups. Interaction is Both − Read − Write + Original. Changes against Original met the registered rule for Taiwan Chinese in both views. Each other language lost at most one answer. The overall result remains only 99/768 per view. No single-switch contrast alone had a positive lower limit in Taiwan Chinese.

## A numerical qualification

Two batches can have the same members and different padded widths if one question needs an extra run. In a follow-up using the saved records, 31 of 77 batches changed width. For 419 requests the glyphs were unchanged but neighbours changed the padding. Among them Read changed 40 answers. Among 736 with unchanged readings and unchanged padded widths, none changed. The original conditions held the batches and order fixed. The finite-precision comparison leaves a possible contribution from padding.

| Language | Field | New marks read | Width only | Replies changed | Neither | Replies changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| EN | Typed | 0 | 100 | 11 | 156 | 0 |
| EN | Print | 0 | 97 | 11 | 159 | 0 |
| SC | Typed | 0 | 85 | 5 | 171 | 0 |
| SC | Print | 0 | 87 | 5 | 169 | 0 |
| TC | Typed | 190 | 25 | 4 | 41 | 0 |
| TC | Print | 191 | 25 | 4 | 40 | 0 |

Numbers above compare Read with Original. We kept every observation in the published comparison. A new controlled test should pair both readings at the same padded size and use new question groups before any general release.

## Verification and cost

Original reproduced the full previously fitted record for all 1,536 requests, including scores and stops. Reopening all 6,144 replies verified 47,208 returned marks and 33,971 steps. A separate implementation reconstructed all answers and 36 interval comparisons, with zero discrepancy in the comparisons. One CPU core, no swap and one RTX 4090 D for the GPU stages. Host memory is the process group peak. GPU memory is peak allocation. Energy covers the whole board, including other activity on that device.

| Stage | Wall s | CPU s | Host GiB | GPU GiB | Board Wh |
| --- | ---: | ---: | ---: | ---: | ---: |
| [emit](emit.json) | 190.14 | 174.87 | 6.86 | 9.59 | 9.73 |
| [reopen](reopen.json) | 33.96 | 33.87 | 1.51 | — | — |
| [grade](grade.json) | 5.23 | 5.19 | 0.94 | — | — |
| [check](check.json) | 1.02 | 1.01 | 0.59 | — | — |
| [padding](padding.json) | 0.41 | 0.23 | 0.65 | — | — |

[Executable comparison](../../../research/question_alphabet/)
