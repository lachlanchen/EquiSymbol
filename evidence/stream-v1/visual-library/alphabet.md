# When a picture keeps its meaning after its number changes

[Lean source](../../../research/formal/PageAlphabet.lean) · [Kernel receipt](axioms.json) · [The photographed reading test](protocol.md)

A reader that memorizes 4 can seem correct on a page where 4 happens to mean the seal form. Move the first entry to the bottom, and the seal form becomes 3. Choosing 4 again returns a different picture. The reader must change its feedback digit to keep the same ink. For a repeated drawing or a second question this issue recurs at every step.

### Transfer of an entire answer

Give each distinct rectangle one address and reserve 0 for stop. The map $e_v$ pairs marks with numbers in view $v$. Its inverse recovers the mark. To compare two views after writing the same marks, we read each mark back under the corresponding numbering. A question about order therefore tests two different token histories even if the **physical** prefixes match. We never force one view to accept the other's numbers.

For two raw score vectors, pull both back to the alphabet of physical marks and stop, giving $s$ and $t$. At a shared physical prefix let $a$ be the original winner. The original margin and the width of the change are

$$
g=s(a)-\max_{b\ne a}s(b), \qquad
w=\max_b (t(b)-s(b))-\min_b (t(b)-s(b)).
$$

If $g>w$, the winner is unchanged. Subtract the midpoint of the two extreme score changes. The remaining perturbation has absolute value at most $w/2$ in every coordinate, so it cannot close the gap. A large common offset is harmless. Equality is insufficient because ties can break by row number. The result includes competition with stop. By induction the same inequality at each reached prefix guarantees the same entire output, including the difference between a cap and a natural stop. This sufficient condition can fail on identical replies.

### Cancellation of address preferences

Suppose we consult every cyclic numbering. At a common physical prefix each mark visits every number exactly once. In the sum of aligned logits, any additive preference for a **digit** has the same total for every mark. No such conclusion holds for stop, which never moves. If the rest of the score is content plus a common per-view offset, the order among drawings is the order of their content scores. Interactions between content and position do not have to obey that decomposition.

Even without this model of bias, the full aligned sum has the same value under every change of starting rotation. A deterministic choice on physical marks, including a physical tie order, thus gives the same complete sequence for every starting rotation. If all views have the same strict physical winner, pooling preserves it. This calculation costs up to nine views. The registered single-view comparison does **not** use that ensemble. All theorems concern selection and stability. They place no lower bound on semantic accuracy.

### Measurement before the first model comparison

After both frozen releases and their ordinary grades, compare every original page to its registered cyclic shift, then separately to its label-erased version. Include both arms, every question and each observed stop. Count unchanged action sequences, unchanged ink and stop, gains, losses, correct in both views and unchanged wrong replies. Also show how often a fixed nonempty action sequence changes its physical referent. Compare scores only up to and including the first divergent choice. Use exact integer scaling for the stored floating-point logits. A certified step with a physical disagreement invalidates the calculation. Record full-sequence certificates on the actual prefixes.

Use the existing research library, with the page supplied, and no new inference. Recheck all released score and pixel bindings. Restrict the replay to one CPU core, 8 GiB, no swap and 90 minutes. A poor result motivates testing canonical numbering on a separate comparison. A stable but mistaken result calls for improving reading and learning.

Reproduce the formal check from this repository with the companion Mathlib build.

```sh
python research/check_stream_theory.py --output /tmp/page-alphabet.json PageAlphabet
```
