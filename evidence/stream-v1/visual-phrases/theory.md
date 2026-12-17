# Why a reader can group pictures and still quote part of a word

[Reader](../../../equisymbol/phrase_reader.py) · [Registered test](protocol.md) · [Lean derivation](../../../research/formal/StreamPhrase.lean) · [Nine checked results](theory.json) · [Training address check](../../../research/visual_phrases/coverage.py)

A word may occupy five marks on one page and two in a different script. Replicating its start score at each position gives it a built-in advantage. When the end scores also repeat and every pairing is legal, a pair of runs of lengths $m$ and $n$ receives $mn$ times its original unnormalized mass. This affects the training distribution even if the highest individual logit stays unchanged.

## Preserve one mass and the relative preferences inside it

Let $a>0$ be a start weight for a run. Let $p_i>0$ be a local weight for each of its physical positions. Two requirements fix the split. The physical weights must sum to $a$, and the odds between positions $i,j$ must remain $p_i/p_j$. The unique solution is

$$
x_i=a\,\frac{p_i}{\sum_j p_j}.
$$

Indeed, summing $x_i p_j=p_i x_j$ over $j$ determines $x_i$ directly. This argument works for every nonempty run. Apply the same rule separately to the end. Padding, controls and any virtual initial space without a physical position receive no mass. In `distribute`, $a=\exp(A)$ and $p_i=\exp(u_i-c)$, where $c$ is the largest local score of a valid cell. Subtracting $c$ leaves the split unchanged. The sum in the log normalizer includes a term equal to one, so the lower clamp at one has no effect on active runs in exact arithmetic.

## What survives the joint decision

Let $y_j$ be the end weights with total $b$. For legal pairs let $k_{ij}$ be the exponential of the learned endpoint interaction and length score. For all other pairs set $k_{ij}=0$. The total weight of all intervals between the two groups is

$$
Z=\sum_{ij}x_i y_j k_{ij}.
$$

If every multiplier equals $c$, then $Z=abc$, independent of the two run lengths. More generally, if $0\le k_{ij}\le C$, each candidate weighs at most $Z\le abC$. An implementation may omit the entire pair of groups from a **maximum** search if $abC$ is strictly below an already observed weight. Equality can lose ties. This test does not preserve the softmax denominator. The evaluated implementation retains the entire legal band, including the information needed to report interval probabilities.

The legality mask matters even inside a single short word. Suppose the endpoint laws coincide, the other multipliers are one, and only the ordering $i\le j$ constrains the interval. Then

$$
2Z=a^2+\sum_i x_i^2.
$$

Swapping indices exchanges the two triangles, which together count the diagonal twice. With $m$ equally likely positions, the fraction retained is $(1+1/m)/2$. Endpoint conservation alone therefore cannot remove all length effects in a span model. The camera, language model, errors of transcription and learned interaction remain empirical questions.

## Connection to the implementation

The kernel checks finite real-valued statements. The [tensor tests](../../../research/visual_phrases/test_reader.py) compare padded values and gradients with independent per-run log softmaxes. A separate training-only count asks how often every accepted answer would disappear if the reader had to select *whole* runs. It allows the start at a leading space or at the first following glyph. The accompanying numerical check uses the first 32 layouts in each training collection with independent random log scores of standard deviations 1 and 25. It measures the residual in log mass using an independent double-precision reduction. These checks do not score language understanding.
