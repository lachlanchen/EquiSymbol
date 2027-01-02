# Choosing a visible interval

A drawing and a word can share an answer space. A reader assigns three values to each of the $n$ observed glyphs. The first two give evidence for the left and right edges, and the third supplies evidence for belonging to the answer. A width bias $b$ is shared by the page. For a left edge $i$ and a length $d$, the energy is

$$
E(i,d) = a_i + z_{i+d-1} + \frac{H_{i+d}-H_i}{\sqrt d}+b_d,\qquad
H_j = \sum_{k<j} h_k.
$$

Each legal interval occupies one cell of a band with the start as row and width minus one as column. If $m=\min(n,128)$, the band contains $mn-m(m-1)/2$ legal cells. In particular a 400-glyph page has 43,072 possible answers. We first accumulate the $n$ interior values. Each candidate then needs two lookups for the interior, irrespective of width. A returned single glyph keeps its interior evidence. This matters when it has no name.

## Why the ends interact

For independent ends, $a_0+z_2>a_0+z_3$ forces $a_1+z_2>a_1+z_3$. A model using only those two endpoint scores cannot prefer end 2 for start 0 and end 3 for start 1 on the same page. An interval layer with a positive bias only at length three can make both strict comparisons on four glyphs. This proves an expressive difference, with no claim that a particular fit exploits it.

For a paired glyph stream $(o_j,r_j)$, select the same interval in both components. Projection to original ink before or after selection gives the same result, as does projection to the proposed reading. Even when the recognition of a word is wrong, a reader can examine its actual source. The theorem concerns the given observations. Missing ink at acquisition is outside its scope.

## What is checked

Ten results in [Lean](../../../research/formal/MixedIntervals.lean) cover the legal grid and unique address, the cumulative sum and energy identity, the one-glyph case, the expressive distinction, the two physical projections, length and a sufficient score-margin condition for a stable winner. The [kernel record](kernel.json) contains the individual dependencies. These are facts about the rule in exact arithmetic. The [physical replay](../../../research/mixed_intervals/reopen.py) also checks the actual serialized endpoints, independently recomputes the band in double precision and records disagreements. A small observed numerical difference is not a proof of future stability.

```sh
python -m research.check_stream_theory MixedIntervals
python -m pytest -q tests/test_mixed_intervals.py tests/test_interval_replay.py
```
