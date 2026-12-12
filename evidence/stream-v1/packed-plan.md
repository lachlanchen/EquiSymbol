# Does packed training preserve the intended gradient?

The [training order](chat/order.json) contains millions of short episodes. Padding them separately to 1,024 positions wastes computation. Concatenation without isolation lets a question attend to other examples. Require the same prompt states, memory support and gradient as independent training under the [specified objective](adaptation-plan.md).

## Compact loss

At a target, let $a$ denote the total probability of copies of its symbol after normalizing over the available content positions. Let $p$ be its language probability and $g$ the sigmoid probability of copying. Conditional on the emitted target, the probability of copying is

$$
r = g a / ((1-g)p+g a).
$$

With no memory set $g=r=0$. With no match set $r=0$. Let $u$ be the categorical distribution, $b$ the full attention and $d$ the attention renormalized over matching positions. Set $d=0$ in the no-match case. The three derivatives of the mixed training loss are

$$
(1-0.8r)(u-e_y), \qquad 0.8(g-r), \qquad 0.8r(b-d).
$$

These follow by differentiating the negative log of total probability and adding the separate 20% vocabulary loss. Multiply each derivative by the same label weight and the reciprocal global denominator. The width-64 addresses may use a blocked dot product. A key must be in the same episode, visible in the causal past including the consumed symbol, and addressable. For the gate-disabled branch compute only the first derivative with $r=0$.

## Before fitting

The CPU assembly check below documents the code for a verification pass already in progress. The numerical comparisons are specified before their execution.

* Reopen every source file and reassemble both packed streams on CPU. Check target masks and denominators on every pack, the first and last packs, the one with the most padding and 17 evenly spaced packs position by position, plus at least 1,024 original plain blocks per stream. Hash all packed arrays. Refuse the release if a position escapes its boundary, any source hash or count differs, or the global divisor differs by a relative $10^{-6}$. Use one core, 6 GiB, no swap and at most 45 minutes.
* Test independent and packed CPU computation in double precision on uneven episodes, a matching symbol only in an earlier episode, multiple copies, missing matches and absent addresses. Include a long boundary across multiple score tiles. Compare gradients to $10^{-8}$ absolute tolerance and check the identity of unaffected logits when the preceding episode changes.
* With the corpus fit complete, run a bounded preflight on real training examples. Compare grouped variable-length attention, rotated positions and compact losses to the independent PyTorch calculation. Require relative gradient norm discrepancy below 0.06, mean target loss discrepancy below 0.025 nats and exactly unchanged unrelated episodes in the same batch. Check the distributed gradient on the same packs against a single-worker accumulation with relative error under 0.01. Check actual optimizer steps, finiteness, data order, board headroom and time. Reset the trial weights and optimizer. Allow one exclusive owner with 14.6 GiB allocated per device, 24 GiB host, zero swap and 30 minutes. Correct a failed implementation and rerun these checks before any fit. Keep the evidence for each attempted path. Do not use any development or test accuracy to tune the implementation.
