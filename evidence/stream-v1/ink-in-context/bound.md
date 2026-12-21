# How much information about a word enters a location loss?

[Experiment](geometry.md) · [Checked mathematics](../../../research/formal/SlotGeometry.lean) · [Axiom report](geometry-proof.json)

Consider the **target side** of the loss. The inputs to the trainable projection contain the edited page and a question. A separate frozen pass on ordinary print supplies an intact vector for each replaced word. The question here is what the learner could do without that second pass during the new update.

Write $x_i$ for the intact state divided by the square root of its dimension. Let $p$ be the probabilities of the slots, $y$ the correct slot, $e_i=p_i-1_{i=y}$ and $B=\sum_i e_i^2$. Define $D_{ij}=\|x_i-x_j\|^2/2$. The following equality is pointwise for every choice of probabilities.

$$
L=\|\sum_i e_i x_i\|^2=-\sum_{i,j}e_i e_j D_{ij}.
$$

On expansion, each term containing just $\|x_i\|^2$ or just $\|x_j\|^2$ vanishes because $\sum_i e_i=0$. This leaves the inner products. The origin, orientation and ambient dimension of the target coordinates disappear. On a page with two drawings, $L=D_{12}B$. Differences in accuracy between quadratic supervision and predicting the missing word could therefore arise from changing the weight of a page. The representations of the two words can be exchanged without changing the objective or its derivatives.

## More than two possible addresses

Suppose the off-diagonal distances lie within $r$ of $a$. On $n\le4$ slots with a single labelled answer,

$$
|L-aB| \le r \left[\left(\sum_i |e_i|\right)^2-B\right] \le 2rB .
$$

The first inequality removes the diagonal and bounds each remaining distance error. For the second, the total wrong probability $w$ equals $-e_y$, so $\sum_i |e_i|=2w$. There are at most three nonnegative errors. Cauchy–Schwarz gives $w^2\le3\sum_{i\ne y}e_i^2$, hence $4w^2\le 3B$. If $a>2r$, the relative error with respect to the scaled quadratic loss at any imperfect forecast is at most $2r/a$.

The factor two is attained. Put the correct slot at the origin and the other positions at $(2,1,0,0)$, $(2,0,1,0)$ and $(2,0,0,1)$. Three distances are 1 and three are $5/2$. Their mean is $7/4$. With a uniform prediction $B=3/4$ and $L=39/16$. The difference is $9/8$, exactly $2rB$ for $r=3/4$. Here $D$ always denotes half the **squared** distance.

The qualification matters. For three collinear states $-1,0,1$, a reader assigning half its probability to each extreme can reconstruct the middle state perfectly while assigning it zero probability. Softmax can approach that limit. Small vector loss alone does not certify correct decisions. The empirical test counts original drawings at the correct locations, including every case where the detector supplied no choices.

## Scope and reproduction

The [matched comparison](geometry.md) uses actual off-diagonal means in one control and equidistant anonymous codes in another. The latter reduces to the [quadratic score](https://www.tandfonline.com/doi/full/10.1198/016214506000001437). The distinction concerns training. A new claim of fewer deployed parameters would require a separate comparison because the scoring heads have the same size.

Run the following from the EquiSymbol checkout with Lean 4.12.0 and the recorded mathlib build.

```sh
python research/check_stream_theory.py SlotGeometry
```

The 12 declarations include the exact distance identity, the special case of two slots, the bound, the attaining example and the impossibility of solving both questions with one question-independent choice. They concern the ideal mathematical loss. The floating-point implementation is tested separately [on values and gradients](../../../tests/test_ink_in_context_geometry.py).
