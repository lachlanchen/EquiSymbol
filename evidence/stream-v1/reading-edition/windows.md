# A legible address sheet with a fixed number of rows

[Protocol](protocol.md) · [Implementation](../../../equisymbol/visual_dialogue/reading_windows.py) · [Lean](../../../research/formal/ReadingWindows.lean) · [Kernel record](proof.json)

The writer has nine local picture addresses. A page reader can propose thousands of ordered boxes. Consecutive boxes can share an address. Which boxes should be grouped if the smallest visible scale matters?

A display row fits $W \times H$ pixels. Let $x,y$ be the width and height of the tight rectangle enclosing a contiguous group. Use the integer numerator
$$ c = \max(WH,xH,yW). $$
The scale available without enlargement is $WH/c$. Over all partitions into at most nine groups, maximizing the minimum scale amounts to minimizing the largest $c$. This objective applies before display rounding and resampling. The writer returns the selected rectangle from the original page at its original resolution. Equal rectangles at different source locations share an address and keep all locations.

## Why the two neighboring thresholds certify a solution

At any cost threshold, take the longest legal prefix and repeat. After $i$ rows this rule reaches at least as far as any other legal partition of the same length. To see the induction step, consider the next block of the other partition. If it ends beyond the current greedy boundary, its remaining suffix fits because its bounding rectangle is contained in the original one. The longest available prefix reaches at least the end of that suffix. This argument also works for vertical lines, overlapping rectangles and changes in column order. It assumes that the reading order is fixed.

Lean proves the geometric containment and cost lemmas. For an arbitrary sequence of tight bounding boxes it then proves the reachability equivalence `feasible` and the threshold certificate `minimax`. Empty pieces in the formalization allow unused rows. A complete path at $b$ plus failure at $b-1$ proves optimality at $b$. Binary search with linear passes uses $O(n\log c_{all})$ time and $O(k)$ temporary window storage after the ordered input array is available. Splitting a legal group to fill a vacant row preserves the bound. The implementation checks failure at the previous integer whenever a merge is required.

[Tests](../../../tests/test_reading_windows.py) compare all cut sets on small random arrays and exercise ties, duplicate ink, fully transparent channels, clipping, single-pixel inputs and an 8,192-element stream. The Lean theorems concern the partition problem given the bounds. They do not verify the detector or its reading order. Resolving smaller print in the preview does not guarantee better language answers.
