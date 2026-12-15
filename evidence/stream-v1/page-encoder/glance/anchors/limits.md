# When two boundaries agree

An ordered bridge uses a matching chain on each side of an omitted interval in a passage. The left chain ends at question index \(i\), the right starts at \(k>i\). Both touch the omission. Let \(m\) be the number of question cells and charge \(d\) for every skipped cell on either axis **within** either chain. Each matched pair earns four. The opening and closing moves of the two chains are free. Only nonzero matching visual keys create points.

**For a particular gap, the raw ordered score is at most \(4m\). With any positive penalty, equality holds exactly when deleting that gap leaves a contiguous copy of the entire question across the join, using at least one match on each side.** The copy can be part of a longer passage.

The two chains earn at most \(4(i+1)\) and \(4(m-k)\). Equality forces \(k=i+1\) and attainment of each bound. In either chain a missing question cell loses a match and any gap between matches pays a strictly positive cost. Thus each chain is a contiguous diagonal, the left one covering the prefix and the reversed right one covering the suffix. Conversely, matching these two adjacent question pieces attains the bound. With zero cost the count still holds but the pieces may have insertions. The relaxed control can exceed the bound. A one-cell question A on the passage AXA has ordered bridge zero at X and relaxed bridge eight.

## Computing the score

The rolling rectangle stores the largest endpoint value after charging the distance to the lower right corner. Each new rectangle consists of the new corner, its upper rectangle and its left rectangle. Both smaller maxima lose \(d\) with truncation at zero. The new endpoint can use only the previous diagonal rectangle. This prevents spending a matched cell twice on either axis.

For each candidate right index \(k\), the best left score is a prefix maximum on the question up to but excluding \(k\). The best right score ranges over the next 96 possible positions in the passage. At fixed \(k\) these choices are independent. Add the two maxima when both exist, otherwise return zero. Slide the right window to the left. A closer new point of at least the earlier point's score remains in every future window that contains the earlier one. This permits deletion on ties. Each point enters and leaves at most once. Computing all starting and ending fields costs \(O(mn)\) for an \(n\)-cell passage and a fixed number of penalties.

## What the learned map actually gets

* **Separate maxima.** Ask for ABC in AXBCABYC. Each of X and Y attains twelve as both a start and an end. Joining the first start to the last end leaves AC. Its best fixed-gap score is eight. High marginal values have different witnesses.
* **Finite precision.** Split 28 distinct question cells after the 14th and insert one new glyph. The ordered starting score is 112. Inserting another new glyph after the seventh question cell reduces it to 110 at penalty two. Both become 198 after rounding \(255v/(32+v)\). This collision concerns one feature. Other measurements remain available.

Consequently, exact saturation can certify a proposed gap on the raw two-sided score. The compressed marginal features alone cannot provide that certificate. A question may also admit several complete matches or no literal one. Neither the certificate nor its absence establishes semantic correctness.

## Reproduction

The [Lean development](../../../../../research/formal/StreamAnchors.lean) covers the rolling update, exact endpoint recurrence, the two saturation directions, the paired maximum with absent endpoints, domination under window movement and the byte collision. It formalizes the arithmetic and witnesses. Memory indexing, compiler behavior and learned predictions remain outside the proof. The [kernel report](../../../theory/anchors.json) records all 16 declarations. The [three examples](../../../../../tests/test_stream_anchor_limits.py) exercise the actual C++ fields. The [exhaustive checks](../../../../../tests/test_stream_anchor_field.py) compare small chains to enumeration.

```sh
python -m research.check_stream_theory StreamAnchors
python -m pytest -q tests/test_stream_anchor_field.py tests/test_stream_anchor_limits.py tests/test_stream_anchors.py
```
