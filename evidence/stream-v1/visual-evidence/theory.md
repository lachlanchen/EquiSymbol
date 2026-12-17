# When should a visual reader decline a quotation?

[Lean proofs](../../../research/formal/StreamEvidence.lean) · [Kernel check](theory.json) · [Implementation](../../../equisymbol/evidence.py) · [Training and test](learning.md)

A reader can be certain which line looks most promising while having little evidence that any line answers the question. Training it to rank intervals leaves this distinction unspecified. Let the page contain $N$ legal intervals, give interval $i$ weight $w_i=\exp s_i$ and let $S=\sum_i w_i$. An ordinary interval softmax assigns the set $A$ probability $\sum_{i\in A} w_i / S$. Multiplying every weight on a page by the same positive number leaves every such probability unchanged. Even an offset that varies with the question is invisible to this loss.

**A refusal can use that offset.** Give refusal weight $N$ and normalize over refusal and all intervals. Refusal then has probability $N/(N+S)$. It decreases strictly as the common multiplier increases. The prior odds of presence are one at zero scores. Duplicating every interval equally changes neither the refusal probability nor the conditional ranking. Adding a longer passage with different scores can change both.

The unconditional probability of an accepted set factors exactly into the probability of presence and the ordinary conditional probability of that set. Its negative log is the sum of a presence loss and the existing localization loss. A negative example trains the absence probability alone. This explains how the existing visual scores can represent two decisions without introducing a new output picture or a learned symbol for rejection. It does not guarantee that the reader learns the right offset.

**Which decision earns credit?** Assume calibrated posterior probabilities over mutually exclusive outcomes and a fixed partition of the positive outcomes into acceptable classes. Give a correct answer utility $h>0$ and a correct refusal utility $m>0$, with zero credit otherwise. Choose a class with greatest total weight. Quoting it ties or beats refusal precisely when

$$h\max_A\sum_{i\in A}w_i \ge mN.$$

For singleton classes and equal rewards this reduces to $s_{\rm max}\ge\log N$. Total probability of presence answers a different question. For example, three intervals with weight two each give total presence probability two thirds. No particular interval beats refusal under equal rewards. If two intervals denote the same answer, their combined weight of four does beat refusal. For balanced class accuracy the two rewards are proportional to the inverse class frequencies. Neither calibration nor a global partition of valid answers is assured by the annotations. The study therefore fixes a threshold on training-side examples and scores the actual selected ink separately.

**A paired test can reject a shortcut.** On one passage let $a$ be the score on an answerable question and $b$ on an unanswerable one. With an inclusive threshold there exists a threshold accepting the former alone exactly when $b<a$. A passage-only acceptance score cannot solve even one such pair. Ordering is necessary for a joint success. A shared threshold still has to separate the two scores and the returned crop still has to cover the right evidence.

The [checker](../../../research/check_stream_theory.py) elaborates the module with Lean 4.12, enumerates all ten lemmas and theorems and checks their axiom dependencies. These statements concern positive real weights and exact comparisons. They give no finite-precision, learned accuracy or calibration guarantee.
