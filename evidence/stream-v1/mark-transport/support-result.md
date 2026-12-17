# Answers that fit after a name becomes a sign

[Design](support.md) · [Measured counts](support.json) · [Lean source](../../../research/formal/StreamMarkTransport.lean) · [Checked declarations](theory.json) · [Counting code](../../../research/mark_transport/support.py)

A reader that can select at most 96 marks can now reach across a longer passage in the original text. On 45,799 of 45,842 paired training passages, at least one such interval becomes available. Across all eight sources, 147,316,776 of the 2,105,452,836 legal intervals on the edited pages (7.00%) have no legal preimage. These counts weight each page once per question pair. They describe the geometry of the training data. Every one of the 120,188 distinct annotated answers within requests still has a preimage.

| Count across passages | Total |
| --- | ---: |
| Original intervals | 2,360,072,721 |
| Distinct images of those intervals | 1,958,136,060 |
| Edited starts with new choices | 9,874,600 |
| Most choices added at a single start | 94 |
| Reachable intervals missed by taking the first original mark at each start | 1,949,728 |

**Implication for learning.** Map both endpoints of every original interval, adding the probabilities of intervals that coincide. The last original mark at a new start determines reach, but using just that mark would lose probability from the other marks. The implementation keeps all legal student answers in its normalization and sums the teacher loss where the mapped distribution has positive mass. A once impossible answer can therefore be chosen at inference. Under teacher supervision alone, allocating extra probability to such answers still comes at a cost.

The [proof](../../../research/formal/StreamMarkTransport.lean) gives the exact reach boundary, shows that the mapping preserves probability, and gives a strict optimality condition for the expected log score over distributions positive wherever the target is positive. A winning gap larger than the total absolute perturbation preserves the choice. These statements concern exact arithmetic. They do not guarantee that a trained network attains the optimum.

The check enumerated all old intervals on the first two training pairs in each collection and tested 2,048 map and width combinations for lengths one through eight. Counts use the two identical passage maps independently of question length. The measured section took 7.81 seconds on one CPU core. The process used 2.14 GiB at peak and no swap. To reproduce with the [training inputs](course.json), use a fresh output directory tree with the same prepared assets, one pinned core, a 4 GiB memory limit, zero swap and CUDA hidden. Run `python -B -m research.mark_transport.support`.
