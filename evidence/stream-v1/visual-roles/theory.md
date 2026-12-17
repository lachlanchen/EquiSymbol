# Does predicting a hidden phrase suffice for reading?

[Design](protocol.md) · [Lean source](../../../research/formal/VisualRoles.lean) · [Eight checked declarations](axioms.json)

A picture replaces a phrase inside the paragraph. At training time the original reader still sees the phrase. Its pooled contextual direction serves as a target for a projection of the pictured state. This transfer of latent targets borrows from [I-JEPA](https://arxiv.org/abs/2301.08243). The visible and hidden views here differ in their linguistic content. The target network stays fixed and can see the question.

## Detecting prediction that ignores the question

Let $t,u$ be the two unit vectors obtained at the same replacement under different questions. Let $p,q$ be predictions from the changed input. The minimum sum of squared distances achievable by a single vector is $\lVert t-u\rVert^2/2$, attained at the midpoint. This follows by expanding the nonnegative square of twice the shared prediction minus $t+u$. Thus

$$2(\lVert p-t\rVert^2+\lVert q-u\rVert^2)<\lVert t-u\rVert^2 \quad\Longrightarrow\quad p\ne q.$$

This test needs separated teacher targets. If the teacher represents the phrase almost identically under both questions, a small auxiliary loss alone supplies little evidence of binding. The test applies to the two individual errors before averaging over signs or batches.

## Connecting an internal error to a free answer

Fix a correct interval and any competing interval. For their actual score difference $D$, suppose a linear contrast $w$ and intercept $b$ obey $D\ge w^\top p+b-r$, with a valid residual allowance $r$. For every $c>0$, expansion of $\lVert w-2c(t-p)\rVert^2$ gives

$$4c\,D\ \ge\ 4c(w^\top t+b-r)-\lVert w\rVert^2-4c^2\lVert p-t\rVert^2.$$

Strict positivity of the right side for **every** competitor certifies the answer. The competitor set includes ordinary text even when the correct answer is a sign. The criterion also needs to hold for each exchanged placement. A model can predict the latent vector perfectly while a disconnected readout puts another interval first. The counterexample in the source explains why the experiment retains the supervised span loss and scores complete answers. No trained-model residual bound is assumed here.

## Cost of the update

The [implementation](../../../equisymbol/visual_roles.py) uses [low-rank updates](https://arxiv.org/abs/2106.09685) on four linear maps per block. Query, key and value share one input factor, so their concatenated projection costs $4dr$. Attention output costs $2dr$ and the two feedforward maps cost $5dr$ each. At $d=384$, $r=8$ and six blocks, these add 294,912 scalars. Two visual markers add 480. The full count including 20,519,132 reader entries and 406,339 detector parameters is 21,220,863. This leaves room for 54,457 further entries before exceeding one percent of 2,127,532,032.

Only the deployed reader enters the comparison. The target branch and prediction head increase training work. The size bound gives no guarantee about latency or energy.
