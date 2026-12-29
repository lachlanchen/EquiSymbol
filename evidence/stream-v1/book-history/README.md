# A book can answer in its original hand

For a short question about a single character, the reader found the requested page and returned its complete series of drawings in **283 of 384** trials. The earlier pointer did so in 245. With just the subject character, both returned 165 of 192. The answer consists of the actual printed shapes in order. Their identity survives transport even when no token in the output vocabulary matches the drawing.

## Which character did the question ask about?

We used 48 openings apiece from the second volume and a supplement of a Chinese character history. These are familiar books. The [registration](protocol.md) excludes earlier evaluation addresses. The [review](review.json) of subjects, boxes and labels predates inference. It was assisted by earlier optical annotations and carried out by a model reader without independent human adjudication. Prior exposure of components to the works is possible. The questions come from held-out instruction patterns, with a standard and a perturbed print. Each opening contributes several observations.

The camera ran on all 518 and 1,046 pages. It proposed a column on 497 and 641 pages. A complete answer needs the exact requested address, the right number of marks, and at least 0.5 intersection over union with each reference box in sequence. On the right page alone 45/48 and 43/48 series met that criterion. Labels matched throughout only on 44/48 and 31/48. These counts concern the reproduction of a printed sequence. Historical interpretations require additional evidence.

| Supplied edition and question | Previous | One subject in training | Two subjects in training |
|---|---:|---:|---:|
| Volume II, character alone | 86/96 | 86/96 | 86/96 |
| Supplement, character alone | 79/96 | 79/96 | 79/96 |
| Volume II, direct question | 124/192 | 143/192 | 138/192 |
| Supplement, direct question | 121/192 | 140/192 | 124/192 |
| Volume II, both directions in both prints | 7/48 | 6/48 | 32/48 |
| Supplement, both directions in both prints | 5/48 | 4/48 | 27/48 |

The last two rows test *which* of two characters the question requests. For each of 24 subject pairs in a volume we scored each language only when all four answers were complete, reversing the requested character and changing print. Paired training gained 26 and 23 such outcomes over single training and lost none. Resampling the 24 pairs as units gives 95% intervals of 39.6 to 68.8 and 31.2 to 64.6 percentage points. It passed in both languages simultaneously on 13 and 10 pairs. It also lost 16 of 192 direct outcomes net in the supplement, exceeding the prespecified five-point loss limit. The [decision](result.json) keeps the one-subject reader. For two different characters ask two separate questions.

The selected reader returned an answer on 348 of 384 direct requests. It chose the right page on 291, gave the complete series on 283 and also matched every printed label on 239. English questions gave 165 complete series in 192 trials, Chinese questions 118 in 192. Searching both books at once reduced complete direct answers to 276/384. Replacing each full column with its final cell for matching reduced direct answers in the specified edition to 159/384. On comparable standard prints including isolated characters, the generic visual index found the right page on 86 of 288 trials and this specialized reader found it on 229. The generic comparison concerns page rank only.

## How the originals travel

A learned spatial pointer reads the pictured question. The service joins its distribution over candidate marks to uncertain visual readings of the printed column. It keeps bounds for omitted marks and declines a close or unsupported selection. A confident choice can still be wrong. Always inspect the attached page. The [bounds](bounds.md) address the finite search, and the [method](method.md) describes the training.

Both continuations used the same starting weights and 24,576 examples each over six passes. Each has 283,807 trainable parameters and a 1,153,260-byte checkpoint. The single and paired fits took 34.7 and 28.9 s on a 4090 D. The [fit receipt](fit.json) separates these intervals from the 74.3 s training process. The reader also needs its camera, printed alphabet, index and the books. Building the [directory](directory.json) took 453.7 s on one CPU. The two compressed optical files together occupy 17,093,594 bytes. The full probability table for independent verification is separate.

[Verification](seal.json) covered 11,520 selections across all methods and controls. On the 164 distinct pages issued, all 1,125 shapes survived EQG and reading back the output pixels. All 1,125 used the unassigned-shape facility. None needed a vocabulary substitution. The [independent recount](recount.json) checks the choices, complete answers and intervals. The scans and case-level answers remain with the book owner.

## Local reading

On a workstation with the registered volumes and their private optical directory, run `ilm --library`. For only these two works use `ilm --cpu --history`. Choose the historical drawings mode and a volume or both, then give one character or a short request for it. The result includes the selected page, the original shapes and a downloadable EQG. The visual directory does not license distribution of the books. Other installations need their own copies and the corresponding private index.

[Application replay](deployment.json) reproduced both scopes on 960 familiar questions, including the declined cases. It rechecked 721 drawings on all 104 distinct pages issued by this reader and rejected an altered document identity. On the first direct question from each work, typed text, IDs, a glyph sequence, EQG and a picture of the same sequence gave the same selection. On one CPU core median lookup was 252 ms across 1,920 reads. Rendering and checking each distinct page on first use took another 178 ms at the median. The two timings have different denominators.
