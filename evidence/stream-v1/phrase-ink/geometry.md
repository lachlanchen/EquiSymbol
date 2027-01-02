# Choosing a glyph inside a run

The writer can put one glyph or several on the page in a single step. A next-glyph decision needs all the mass assigned to each possible first mark. For instance, suppose the masses for three possible runs “甲”, “乙” and “乙申” are proportional to 8, 6 and 5. Picking the most likely run writes 甲. Minimizing the probability of a wrong first mark writes 乙, since both the short and the long run begin there. The most likely ending at this branch then leaves the page with 乙 alone.

## What the decoder maximizes

Let $s$ be the current set of permitted runs, with mass $m(s) = \sum_{i\in s} p_i$. Include the stop as a separate option at the root. After each glyph, include any run that can end at this point as another branch. For child $a$ the risk of the wrong next choice, weighted by the probability of reaching its parent, is $m(s\setminus a)$. Comparing it with child $b$ is equivalent to comparing $m(a)$ and $m(b)$ in reverse order. This is the content of `next_risk`. Conditioning on a parent of positive mass leaves the order unchanged. The successive conditional probabilities telescope to the probability of the chosen run under that same distribution. This argument resets with each new run. A whole answer can have multiple segmentations.

## When the two rules agree

A run with strictly over half the total permitted mass wins at each branch that contains it. Every alternative at that branch has smaller mass, since it is disjoint. The [decoder](../../../equisymbol/phrase_ink/write.py) uses this shortcut with a numerical guard in mark mode. A tie at exactly half still requires grouping. It evaluates the sums in binary64. The proof uses real arithmetic and does not certify floating-point margins.

Suppose only the runs in a set $k$ have been read. Every possible child has mass between $m(a\cap k)$ and $m(a\cap k) + m(s\setminus k)$. A strict lead over every other upper bound suffices, including for branches with no entries seen so far. An upper bound $u$ for each unread run gives the conservative allowance $|s\setminus k|u$. This second certificate is available for future sparse decoders. The measured implementation still reads the full vector.

## Reproduction

[Lean source](../../../research/formal/RunInk.lean) · [Kernel record](kernel.json) · [Experiment design](protocol.md)

```bash
python -m research.check_stream_theory RunInk
```

All nine results passed Lean 4.12.0 and the axiom check for the [pinned mathlib](kernel.json). The statements concern local decisions, probabilities and risk. Translation quality is an empirical question.
