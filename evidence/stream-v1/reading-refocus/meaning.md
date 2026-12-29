# What should remain unchanged across printings?

Let $p$ be the eye's distribution on $K=7{,}900$ optical keys. Its interface to the passage reader is a vector $x(p)=\sum_i p_i d_i$ with $d_i\in\mathbb R^{768}$. The selected source rectangle is kept separately. In the [registered objective](protocol.md) a clean print gives a target distribution $q$ at the corresponding centre. The student pays

$$L(p,q)=\frac{\|x(p)-x(q)\|^2}{Z},\qquad Z=K^{-1}\sum_i\|d_i\|^2.$$

The common positive divisor and averaging over observed marks do not affect the minimizers for a fixed collection of pairs.

## What the learner can recover

Several original pages may look identical through a small blurred opening. Condition on this one observation. Write $w_a$ for the probability of original $a$, $q_a$ for the corresponding teacher and $m=\sum_a w_a q_a$. Then

$$\sum_a w_a L(p,q_a)=\sum_a w_a L(m,q_a)+L(p,m).$$

The first term cannot be removed by changing the student at this observation. The mean optical law $m$ is feasible, and **every** minimum has exactly its language vector. The frozen reader can make no distinction from these vectors alone. Its input may still differ through visible centres, positions, neighboring marks or segmentation. None of this implies agreement of the returned pixels. A single key at coordinate 1 and an equal mixture of keys at 0 and 2 give an elementary example. This is why the system keeps the input rectangles and scores both the chosen addresses and the final return.

## A change in the optical law

Consider replacing $p$ by $p-a\,u$, where $a>0$ and the new vector is feasible. The reduction in unnormalized loss is

$$2a\langle x(p)-x(q),x(u)\rangle-a^2\|x(u)\|^2.$$

It is positive exactly when the first term exceeds the second. Increasing the probability of an individual name can therefore fail to help if it also moves the reading away from the clean vector. The diagram of operators determines the training calculation. For $g_i=2\langle d_i,x(p)-x(q)\rangle/Z$, the logit signal under the softmax Jacobian is $p_i(g_i-\sum_j p_jg_j)$. Add the separate optical loss and divide by batch size in the experiment. No $7{,}900$ by $7{,}900$ Gram matrix is needed. Only the two projections and the contraction with the residual are required.

[Lean 4.12 source](../../../research/formal/Refocus.lean) · [Kernel audit](kernel.json) · [Gradient implementation](../../../research/reading_refocus/focus.py) · [Checks](../../../tests/test_reading_refocus.py)

The 15 results cover finite mixtures, the lower bound and equality condition, the invariance of functions of the projection, the finite change and contraction identities, and symmetry of the centered probability operator. The softmax differential itself and floating-point behavior are distinct from this real-arithmetic proof. The examples include redundant anchors, joint site shifts, fully unmodified lines and a numerical gradient comparison.
