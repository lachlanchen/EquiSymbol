# Exact training on the characters in a transcript

A 24-character line can contain a repeated name or several rare characters. The number of possible labels on the page is much larger than the number actually printed there. Which part of the alphabet does training need to expand?

The [CTC sum](https://www.cs.toronto.edu/~graves/icml_2006.pdf) runs over all sequences of frame labels that yield the transcript after repetitions merge and blanks disappear. Denote the transcript by $y$, the number of frames by $T$, and the path-to-transcript map by $C$. Let $S$ be the set of labels in $y$ together with the blank.

## A reversible change of alphabet

Every alignment with $C(w)=y$ uses labels only from $S$. Every nonblank label has a first occurrence in a run, and that occurrence is emitted. This also explains why distinct occurrences of the same target must share their code. A new code for a second copy would change the role of the intervening blank.

Take two finite alphabets. The forward map $f$ and reverse map $d$ need satisfy $d(f(a))=a$ only for $a\in S$. Rename the blank as well. Renaming is bijective between the **complete** sets of successful alignments. In the smaller alphabet, extra unused names cannot enter a successful alignment either. This is a statement about every sequence length and every pattern of repeats.

Suppose $Q_t(f(a))=cP_t(a)$ on $S$ at each frame. Then

$$
 \sum_{C'(u)=f(y)}\prod_{t=1}^T Q_t(u_t)
 =
 c^T \sum_{C(w)=y}\prod_{t=1}^T P_t(w_t).
$$

The [training code](../../../research/paired_type/loss.py) halves the retained probabilities and splits the remaining mass over the other columns. The sum of those columns is at least one half. They can all have finite logarithms. Subtracting $T\log 2$ from the projected negative log likelihood restores the original loss. It also restores every directional derivative wherever the mass is positive in a neighbourhood and the original derivative exists. This gives a mathematical reason to use the same loss on a line with no extension characters. The conditional head contributes no gradient there.

## Where the savings come from

There is a distinction between eliminating paths and computing probabilities. The proof permits a different small alphabet in each training example. Computing the retained probabilities of **Table** can still require the full normalizer over 8,192 conditional logits. **Pair** uses two normalizers on 128 and 64 logits. Training gathers a row and column for each distinct extension label. All competing labels in the two marginal softmaxes still receive gradients.

At inference, the target set is unknown. A branch whose entire mass cannot exceed the direct maximum can be skipped. Otherwise choose a best column $j^*$, evaluate all rows against it, take the first winning row and then find its first maximizing column. For any score table with $F(i,j)\le F(i,j^*)$ this recovers the row-major first maximum. This covers monotonically rounded addition of two finite log scores and a common gate. The leading row need not be the first maximum of the isolated row logits after the additions have rounded. The [fixture](../../../tests/test_paired_type.py) checks this possibility.

The approach is restrictive. A product table satisfies $p_{ac}p_{bd}=p_{ad}p_{bc}$ at each frame. It cannot put its entire mass on two diagonal alternatives with zero on the two cross-combinations. High recognition accuracy on familiar shapes therefore does not follow from exact evaluation of the objective.

## Scope and reproduction

[FrameAlphabet.lean](../../../research/formal/FrameAlphabet.lean) proves 13 statements, including the transport and inverse, path sum, loss, derivative, remaining mass, product identity and maximizing address. The [earlier contrast argument](../../../research/formal/LineReading.lean) concerns the coordinates within a single softmax. Both operate on the stated mathematical objects. The present proof neither verifies CUDA kernels nor asserts that two different matrix multiplication shapes will round equally. The GPU preflight compares the complete joint objective and all first derivatives at actual feature vectors. The separate diagnostic preserves any measured disagreement on restoration.

Run from the repository root with the sibling ILM mathlib build available.

```sh
python research/check_stream_theory.py FrameAlphabet
python -m pytest -q tests/test_paired_type.py tests/test_visual_grid.py
```

[Kernel receipt](kernel.json) · [Training design](learning.md) · [Study](protocol.md)
