# Repairing one glyph while keeping the original draft

On 2,048 new questions with the reference page supplied, a second output layer raised the number of strict answers from **1,376 to 1,766**. It gained 390 and lost none. Both writers returned the requested pair of pictures on exactly the same 1,804 questions. The [full layer](../../../../../../../models/glyph-stream/access/full.safetensors) qualified as an option for illustrated questions. Its four-dimensional approximation failed. [CPU replay and the position check](inference/) cover the first 64 earlier lookups.

## What the writer does

The [previous training change](../) taught the writer to copy single characters from the page. Letting those copies feed back into the writer sometimes changed which illustration it chose later. Here the original writer finishes its draft, retaining the hidden states. On each drawing action the new [layer](../../../../../../../radial/ilm/refinement.py) uses the corresponding state to decide between keeping the drawing and copying a cell from the visual input. A copy uses the top eligible source position. The layer receives no character identities, captions, requested periods or answer labels. The pen exposes both streams and their separate action records.

The old copies, their coordinates, all control positions and the length are [invariant](inference/invariance.md). Names, punctuation, citations and the number of pictures can still change. No additional decoder pass or fit was needed. Both versions use the same binary decision from the earlier training. Only the choice of position changes between them.

## Two questions about order in two languages

The [enrollment](panel.json) contains 256 development families and 256 test families, distinct from the earlier panels. Each has an English and a Chinese question about the same two historical stages in both orders. Both requested pictures were new to the illustrated training collection in 231 families and at least one was new in all 512. The sources included Hanziyuan, EvoBC and OBIMD. The training collection already contained 303 of the families. These are new questions and drawings, with possible prior knowledge of the character and its description.

A strict answer ends naturally, passes visual readback, begins with the requested character, contains at least one accepted pronunciation and has exactly the two requested original images in order with no invalid mark. The earlier complete criterion allows the name elsewhere in the reply. When a lookup is required, both criteria also require the correct page. Neither evaluates the truth or fluency of the explanation. Each entry below is a count out of 1,024 with an intact supplied page.

| Writing policy | Strict dev | Strict test | Earlier dev | Earlier test | Pictures dev | Pictures test | Complete with citation dev | Complete with citation test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 688 | 688 | 708 | 714 | 908 | 896 | 708 | 714 |
| Continued with original targets | 703 | 699 | 723 | 724 | 922 | 909 | 723 | 724 |
| Single-copy training with feedback | 885 | 885 | 889 | 886 | 898 | 893 | 886 | 885 |
| Original draft with full layer | 885 | 881 | 893 | 883 | 908 | 896 | 892 | 883 |
| Original draft with rank four | 620 | 614 | 659 | 656 | 824 | 824 | 0 | 0 |

The full layer gained 19.24 percentage points on development (paired 95% interval 15.33 to 23.24) and 18.85 on test (15.14 to 22.85) against the original strict score. Relative to continued training the intervals were 13.87 to 21.88 and 13.77 to 21.88 points. Compared with single-copy training the intervals were −1.56 to 1.66 and −1.95 to 1.17 points. The data provide no clear advantage over that fit. The reason to retain this approach is that it preserves the writing plan. The [protocol](protocol.md) specifies 10,000 paired family resamples, without a correction for multiple outcomes.

Strict English counts went from 395 to 453 and 384 to 441 out of 512. Chinese counts went from 293 to 432 and 304 to 440. Getting all four questions right rose from 99 to 148 families on development and 97 to 139 on test. The first strict gains were at zero-based indices 4 and 19. Against the single-copy training control the first gains and losses were 20 and 65, then 136 and 37.

## Where the change fails

On pages with the pictures rotated under unchanged captions, the target follows the displayed picture. The full layer again preserved every picture-pair grade on both new splits. It earned 888 and 881 strict answers against 685 and 686. These pages measure dependence on the page and would be misleading as historical examples. On an earlier rotated test page (index 384), one drawing of the letter O became a third image. The two original images were still in place. This was the only picture grade lost against the original across the nine cohorts.

The [smaller layer](heads.json) retained 26.8% of the squared singular values of the raw position matrix. It often copied the statement itself (1,021 and 1,024 intact cases), yet no reply passed the citation check. The output position chosen for a short mark can matter as much as a long quotation. Its 2,945 additional parameters save very little against the whole writer. The successful layer adds 82,305 parameters to a writer with 54,752,710, about 0.15% of that count. The visual front end, projection, question pointer and dictionary have separate costs.

## Lookup and reproducibility

On [1,024 earlier questions](../../) with learned page selection, complete answers rose from 548 to 871 and strict answers from 513 to 867. In 863 cases the complete answer included a recognized citation. All four strict answers succeeded in 167 of 256 families. This comparison reuses earlier questions. The new 2,048-question result above uses supplied pages.

The [generation record](freeze.json) covers 7,168 inputs across new and earlier cohorts, with five policies each. It took 717.55 seconds on one RTX 4090 D. The board counter rose by 72.28 kJ during the measured interval. Draft work took 130.60 seconds and applying the full layer added 2.43 seconds in the measured GPU sections. These exclude substantial preparation and recording work. All 48,651 original lifts and 7,168 end positions were preserved. The full layer converted 72,412 drawings into single-cell copies and left 8,302 drawings in place.

Changing batch layout and [replaying the original](replay.json) on the 3,072 earlier queries preserved all 58,553 actions and their lift addresses. Five answers differed only in the first drawn character. Logged floating-point scores also changed. The retention comparison uses the earlier frozen grades. All renders, source pages and reference texts stay private. Public [readback commitments](interpretation.json), [grade records](grades.jsonl.gz), [paired comparisons](result.json) and an [independent recount](recount.json) cover 71,680 outcomes under two readbacks and 441 intervals. The two readbacks interpret the same images.
