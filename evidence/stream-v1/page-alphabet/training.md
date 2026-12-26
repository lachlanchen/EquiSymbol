# Learning a choice between type and original ink

[Study design](protocol.md) · [Equidistant frames](theory.md) · [Learned layer](../../../equisymbol/visual_dialogue/page_alphabet.py) · [Training and replay](../../../research/page_alphabet/)

One question can ask for a picture from a book, then a field in type, then a second picture. A digit printed in the answer and the original mark stored at the corresponding number on a page are different writing actions. The latter may have no known transcription. The writer reads each choice back through its emitted pixels.

Both conditions start with the same frozen Qwen3-VL-8B-Instruct model (8,767,123,696 parameters). Each adds 6,590,465 trainable coefficients to the last ten layers, the switching rule and the address scores. Index encodes just the numbers. Page combines those codes with a second set obtained from the visible rows of the current reference. Both sets live in the same hidden space. The address vectors change, while all pairwise distances stay fixed. The comparison changes the representation at selection and again at feedback. It cannot identify one of these sites as the cause of a difference.

## One training pass

The [request ledger](data.json) contains 6,144 requests on Chinese characters and 6,144 on English words. Four tasks on each of 3,072 entries give 13,824 picture actions, 55,973 typed actions and 12,288 stops. A [shared forward pass](prefix.json) through the frozen layers produced 85,465,746,452 bytes of intermediate data. That step cost 2,154 seconds and 571 kJ on the board. The largest recorded deviation from the ideal Gram matrix was $3.96\times 10^{-8}$ or less. No page required a rank fallback at this step. We kept the same order for both fits and discarded the [initial test updates](trial.json).

| Writer | Steps | Fit wall time | Board energy | Allocated peak | File size |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Index](fit-index.json) | 768 | 1,131.8 s | 317.7 kJ | 16.34 GiB | 26,371,044 bytes |
| [Page](fit-page.json) | 768 | 1,162.7 s | 319.6 kJ | 16.34 GiB | 26,371,044 bytes |

Both fits ran serially on a single RTX 4090 D. Times cover their respective processes, excluding the common preparation. The energy counter covers the GPU board while active. It excludes the host. The files contain the updates alone. Serving still requires the shared model and the book.

## Which computations agree?

On the first training microbatch, evaluating the suffix on the saved prefix and evaluating the whole network agreed exactly for the states and the codes on all 4,000 positions checked per writer. Separately we restored each final update for eight training requests. Step-by-step execution reproduced the original 119 writing decisions per writer, their stops and the final packets. Each step checked conservation of the total action mass in log space to within $2\times10^{-5}$.

Changing how much of the history is evaluated at once affects low-precision arithmetic. Across those eight replies the largest relative hidden-state differences were 1.85% for [Index](replay-index.json) and 2.00% for [Page](replay-page.json). The corresponding address-code differences reached 0% and 3.44%. The stroke check reruns the incremental path. It does not establish that all future batched and incremental decisions agree. These are training examples, with no credit toward the [separate evaluation](protocol.md).

## Reproduction

The [study package](../../../research/page_alphabet/) uses SHA-256 digests of the preceding receipts to identify its inputs. Run the data preparation, prefix calculation and trial once. Fit each writer with the trial digest, then replay each with its own training digest. Check both replays before running the common evaluator. The [source list](../../../research/page_alphabet/study.py) and receipts bind the original numbered pages, question order and code. Complete retraining requires the separately held research collections. The public records contain no copies of those collections or the private weights.
