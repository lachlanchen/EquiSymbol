# Which drawing became more relevant?

A page contains two or more drawings and a question names a place in the surrounding text. One mark may receive attention even when no question has been asked. A heading, the first mark, or the last one on the line may stand out. We compare the attention **to the same occurrence** just before and just after the question. At test time the reader is given only that one question.

[Experiment](protocol.md) · [Implementation](../../../equisymbol/marked_paragraphs/sight.py) · [Fit](../../../research/marked_paragraphs/optimize.py) · [Lean proof](../../../research/formal/MarkedReading.lean) · [Axioms](kernel.json)

### Reading two query positions

Let $u_{hj}$ and $v_{hj}$ be the scaled dot products of the final and initial queries with the key of drawing $j$ in head $h$. Both queries follow every illustrated position. The two normalizers $Z_h^+$ and $Z_h^-$ are positive and can include different ordinary positions. The attention probabilities satisfy

$$
\log a^+_{hj} - \log a^-_{hj}
= (u_{hj}-v_{hj}) + \log Z_h^- - \log Z_h^+ .
$$

The last two terms are constant across drawings. Subtract the mean of each column over the proposed drawings, divide by its positive fitted scale $s_h$, and multiply by its coefficient $w_h$. For the difference of any two scores, the softmax normalizers and the column means vanish exactly. Thus the reader compares

$$
\prod_h (a^+_{hj}/a^-_{hj})^{w_h/s_h}.
$$

Negative exponents are allowed. A large absolute attention weight at both positions need not raise a drawing's score. The implementation extracts two query vectors and only the selected keys per head. It never stores the square attention matrices. The head index runs over all layers. The score concerns the native attention computations at those layers. It is not a causal attribution of what the whole transformer would write.

### What two questions add in training

Write $A_{pi}$ for the score of position $i$ given question $p$. Compare two assignments on the same page. The log odds in favour of giving $i$ to $p$ and $j$ to $q$ are

$$
D_A(p,q;i,j)= A_{pi} + A_{qj} - A_{pj} - A_{qi}.
$$

This follows by taking the ratio of products of independent softmax probabilities. Condition on these two candidates each being used once. Any preference for an individual question or a particular position cancels. The result also has a converse. Two tables have identical contrasts exactly when they differ by a sum of a question effect and a position effect. In fact, fix just one question $q$ and one position $j$. If every contrast anchored at this corner agrees, then, with $E=B-A$,

$$E_{pi}=E_{pj}+(E_{qi}-E_{qj}).$$

The contrast therefore measures an interaction and cannot by itself determine the individual answers. For example, scores $(2,0,4)$ and $(0,2,4)$ give a contrast of four in favour of the first two positions in order, yet both questions independently choose the third. We retain the individual loss in every fit. The two-question term is used during training only. A good assignment conditional on two known alternatives is insufficient evidence of successful reading.

### What an optimizer residual certifies

With the camera, transformer and scales fixed, all scores are linear in the new coefficient vector $w$. Each individual negative log probability is a log partition minus a linear term. The extra assignment loss $\log(1+\exp(-D_A))$ has the same form with two scores. The tangent inequality follows from $\exp(t)\ge 1+t$ applied to the change in each normalized log probability and averaged with its old probability. Nonnegative sums preserve the inequality. In exact arithmetic the quadratic penalty adds $\|d\|^2/200$ above the tangent for a step $d$. Thus, for all $d$,

$$
F(w+d) \ge F(w)+\langle \nabla F(w),d\rangle + \|d\|^2/200
\ge F(w)-50\|\nabla F(w)\|^2.
$$

The last inequality is completion of squares. It bounds the possible remaining improvement in this regularized **training objective**, even if a fit stops at the iteration cap. The reported residual uses double precision and has no interval rounding guarantee. The proof makes no prediction about accuracy on unseen paragraphs.

The 12 Lean declarations cover the real-valued identities, identification from anchored contrasts, the counterexample and the residual bound. They assume the prescribed score tables or the tangent premise as appropriate. Extraction of actual keys, normalization, derivatives, answer pixels and sampling are separate numerical checks.

Run the [standalone checker](../../../research/check_stream_theory.py) with Lean 4.12 and the recorded mathlib project.

```sh
python -m research.check_stream_theory MarkedReading
python -m pytest -q tests/test_marked_paragraphs.py
```
