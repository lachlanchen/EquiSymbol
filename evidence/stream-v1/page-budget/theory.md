# How large can the small print appear?

At a fixed vision budget, keeping every pixel of ink rules out most losses from cropping. A tighter page can still run two codes together, or change which columns look aligned. The constraint here comes from the width of a blank band at the scale of the **reader**.

For each axis let $a$ count the positions that must be retained, $d_i$ the lengths of the other blank bands and $t_i$ a target clearance in camera pixels. A candidate minimum scale is $k/128$ camera pixels per source pixel. Write $u_i$ for the number of retained pixels in band $i$. Require $u_i=d_i$ or $u_i k\ge128 t_i$, with $u_i$ integral and no larger than $d_i$. Thus an already narrow gap can stay as narrow as the original. For a fixed $k>0$, the least span is

$$
a+\sum_i \min\left(d_i,\left\lceil128 t_i/k\right\rceil\right).
$$

Each term is the smallest integer satisfying the disjunction. The allocation attaining the minimum is unique because every increase contributes to the total. There are many equivalent choices of which white rows to keep.

Let $X_k,Y_k$ be the two least spans. One merged patch covers $32\times32$ camera pixels. If the two horizontal and vertical scales are each at least $k/128$, every grid must use at least

$$
\left\lceil {kX_k\over4096}\right\rceil
\left\lceil {kY_k\over4096}\right\rceil
$$

positions. In the absence of aspect constraints, the bound is attained by the two separate ceiling dimensions.

**The cost need not increase with scale.** With 32 ink positions and three 96-pixel gaps of target width 8, each retained gap at tick 31 has length 34. The numerator is $31(32+3\cdot34)=4154$, requiring two patches. At tick 32 each gap has length 32 and the numerator falls to 4096, requiring only one patch. A binary search can discard a better solution.

The [implementation](../../../equisymbol/visual_dialogue/page_budget.py) sums sorted lengths with cumulative counts. It eliminates ticks whose lower bound exceeds the position cap. From the largest remaining tick down, it checks the model's actual grid, which also considers aspect ratio. Unmodified print is the lower baseline. If the resulting scale reaches the highest tick left by the bound, the certificate excludes a better admissible integer tick in the tested range. Otherwise the reported gap is an upper bound on what an improved allocation could recover.

The [11 Lean results](../../../research/formal/PageBudget.lean) cover clearance, minimum extent, the patch bound, its unconstrained attainability, the certificate and the nonmonotone example. The [receipt](proof.json) records the kernel and dependencies. Pixel reconstruction is checked separately at execution. Nothing here assures that a sampled stroke is legible, that typographical emphasis survives or that a model retrieves the intended cell.
