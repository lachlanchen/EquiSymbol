# Changing the question on the same visual page

[Design](student.md) · [Instructor](supervision.md) · [Comparison](result.json) · [Costs and outputs](freeze.json) · [Earlier readers](../grouped-reading/)

The new reader found the evidence for both questions more often than the original reader. Its lead over the same-sized visual control was small and uncertain. Keep the existing model. This comparison gives no clear reason to add the representation objective to the training recipe.

## What changed during learning?

The [instructor](https://huggingface.co/deepset/xlm-roberta-large-squad2) supplied information about competing locations and the change in hidden state between two questions. Its coverage was 328,674 of 335,002 training requests and 44,494 pairs. The student always saw the pictured request and had its own annotated source positions. All three fits used the same two traversals as [Grouped](../grouped-reading/), 20,954 updates and 670,004 exposures. **Full** matched the instructor distribution. **Conditional** taught only relative preferences among locations outside the annotated set, following the separation of non-target knowledge in [Zhao et al.](https://arxiv.org/abs/2203.08679). **Change** also predicted the centered difference between the two instructor states at corresponding page positions.

The latter is a supervised use of representation prediction inspired by [I-JEPA](https://arxiv.org/abs/2301.08243). Subtracting responses to two questions cancels a shared additive page signal. Centering across positions cancels a question-dependent offset common to the page. Neither operation guarantees that the remainder identifies the requested fact. Each student updated 1,339,874 deployed parameters. Only Change trained a further 32,768 weights, discarded at inference. The GPU fits took 477, 477 and 481 seconds on one RTX 4090 D, separately from the instructor. [Full](full.json) · [Conditional](conditional.json) · [Change](change.json)

## Answers from pixels

Each column pair gives counts on the clean and JPEG versions, respectively, of 512 development documents. There were two questions per document. A site hit requires the returned region to contain exactly the annotated visible marks. Spelling allows whitespace differences but requires the complete text. Both sites count documents on which both questions were located, with no supplied answer options. The glyph column uses already separated input. All three fits returned on all 6,144 registered requests per model including the controls. These are previously examined pages.

| Reader | Glyph site /1,024 | Print site /1,024 | Both sites /512 | Spelling /1,024 | Site without question /1,024 |
|---|---:|---:|---:|---:|---:|
| Original | 325 | 314, 323 | 65, 71 | 287, 294 | 27, 35 |
| Interaction | 350 | 337, 336 | 73, 73 | 311, 306 | 91, 97 |
| Grouped | 368 | 347, 351 | 75, 78 | 324, 322 | 94, 94 |
| Full | 382 | 349, 358 | 75, 75 | 329, 332 | 91, 87 |
| Conditional | 384 | 353, 362 | 75, 78 | 333, 334 | 91, 86 |
| Change | 378 | 357, 363 | 79, 78 | 335, 336 | 88, 89 |

Both questions on the same document provide a stronger test than individual totals. Averaged across views, Change gained 2.05 percentage points over Original (paired 95% interval 0.20 to 3.91), 0.39 over Grouped (−0.98 to 1.76) and 0.39 over Conditional (−0.39 to 1.17). Dropping four documents with possible pretraining matches leaves the last two intervals crossing zero. The average spelling gain over Grouped was 1.22 points (0.15 to 2.34), a secondary outcome. The clean and JPEG site counts for Change were 157 and 158 in English news, 87 and 94 in English reviews, 74 and 67 in Chinese news, and 39 and 44 in Chinese reviews, each out of 256. Chinese reviews remain particularly difficult.

## Cost at the same input boundary

The full Change system with camera and pen has 20,898,266 learned weights. Qwen has 2,127,532,032. Qwen freely generated text and had to stop for spelling credit. It answered 269 and 270 questions exactly and supplied no page rectangle. The worst collection lower bounds on the Change spelling difference were −6.64 and −5.08 percentage points. Both miss the three-point requirement. The 101.8-fold ratio in parameter count therefore does not establish equal performance.

Median wall times for three passes of 128 requests were 3.876 and 4.337 seconds for Change against 39.039 and 37.173 for Qwen. This is a 10.07-fold and 8.57-fold ratio for the full pass. Individual request medians were 27.81 and 30.57 ms against 138.87 and 136.54 ms. This comparison used the ordinary inference path. The [independent typeface study](../reading-confirmation/) used a different, optimized path and different material. Its clocks cannot be attached to the models here.

The first scoring process rejected an 8 GiB allowance before inspecting a prediction. The same scorer ran under 5 GiB against the unchanged outputs. The aggregate [result](result.json) binds its inputs, code and complete private reply ledger. Questions, pictures and individual predictions stay local.
