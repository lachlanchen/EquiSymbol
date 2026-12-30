# What a long-document reader must retain

One page can produce millions of candidate intervals. The next stage only needs the winning location with its mass, the sum of all interval masses, and eight numbers for the learned replies. This statement concerns the deployed single-answer rule. A list of the top five intervals, for example, needs more information.

[Lean source](../../../research/formal/SweepReader.lean) · [Twelve checked statements](kernel.json) · [Numerical implementation](../../../equisymbol/sweep_attention.py) · [Independent check](../../../research/reading_volume/seal.py)

## One unit of attention

Give each active query start a vote distributed in proportion to the number of matching starts per sheet. The vote counts as the squared length of that shared run. Add one background vote distributed in proportion to the lengths of the sheets. The declarations `count_vote`, `prior_normalized` and `every_page` give a positive distribution on all nonempty sheets. This holds for any real run widths. The particular square weighting is a prediction about useful evidence to be tested. It does not follow from normalization.

Within a sheet, each sliding window has a range of starts that it alone can commit to. For the uniform control the page mass times the fraction of starts owned by one window is exactly the window's fraction of all starts (`flatten`). Extending the visible context past the last owned start does not change that fraction.

## The information needed for the winner

A quotation has a sheet and an interval. Each copy has a distinct coordinate even if it spells the same answer as another. Each learned reply instead has a single address with many possible generating routes. For sheet weight $p_j$, interval factors $u_{jx}$ and learned factors $v_{jw}$, a quotation has mass $p_j u_{jx}$ and a learned response has mass $\sum_j p_j v_{jw}$. The total is

$$Z=\sum_j p_j(\sum_x u_{jx}+\sum_w v_{jw}).$$

The result follows by distributing the weights and interchanging finite sums (`denominator`). The selected location in a sheet dominates every other location on that sheet because the factor $p_j$ is nonnegative. The summary preserves its score and all pooled reply scores (`picked`, `dropped`, `decision`). For a fixed tie order, retaining the earliest equal local maximum and choosing the earliest equal winning representative gives the earliest full-space winner (`stable`). Divide that mass by $Z$ to report a probability. The calculation is exact over the reals. The machine implementation uses log arithmetic and has a separate numerical check.

A route with mass two on each of two sheets beats a single location with mass three after pooling. Dropping both routes for losing their local contests destroys the winner. Normalizing locally also changes decisions. Suppose two equally weighted sheets have quotation scores 4 and 3 and total scores 8 and 4. Local normalization favors the second location. The whole-document rule favors the first. Both comparisons are checked in `counterexamples`.

## When can one stop looking?

A gain bound for a learned reply on omitted sheets is the sum of its prior-weighted upper bounds there (`tail_bound`). Each omitted quotation has only one such term. Compare every rival's current mass plus its bound against the incumbent's current mass. A strict win certifies the full decision (`certify`). A weak inequality need not preserve the first address. Selecting the three largest attention weights alone supplies no such guarantee. We evaluate that option as an approximation. None of these statements assumes a correct transcription or guarantees that the most probable answer is true.
