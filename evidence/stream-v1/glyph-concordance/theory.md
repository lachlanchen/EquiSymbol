# How far can an error in one note travel?

[Search design](protocol.md) · [Implementation](../../../equisymbol/visual_dialogue/glyph_concordance.py) · [Lean source](../../../research/formal/GlyphConcordance.lean) · [Scope and axiom check](proof.json)

Consider a fixed page of a volume. Hold the page bank, its frequencies and its visual matching score fixed. For a note with $m$ ordered positions let $D(j)$ denote the highest value of any disjoint collection of matching intervals ending by position $j$ (exclusive). Index from zero. The weight $w(i,j)$ of $[i,j)$ depends on the ink it contains and its length. Starting with $D(0)=0$,

$$
D(j)=\max\big(\{D(j-1)\}\cup\{D(i)+w(i,j): [i,j)\ \text{matches, } 1\le j-i\le8\}\big).
$$

The last position is free or belongs to one rightmost interval. Removing that interval leaves a valid earlier solution. Conversely any optimum up to its start can precede it. These two inequalities give the recurrence. The implementation stores the first optimum at each step, retaining a concrete witness of every accepted match. Counting all overlapping intervals would let a single visible mark vote repeatedly.

## Editing the question

A substitution or deletion can touch at most one interval in a disjoint optimum. Insertion breaks only an interval straddling the cut. Remove that one and shift the remaining indices. Every other match keeps the same pixels, frequency and value. In a volume of $N$ pages the loss is therefore at most

$$
B=4\,\operatorname{round}(1024\log_2 N).
$$

The reverse edit gives the same bound on gains. Applying it $m$ times limits any score change to $mB$. Consequently the top page cannot change under at most $m$ such edits if the margin over the next page exceeds $2mB$. Equality of the two bounds can leave a tie. A zero margin need not indicate a change. The margin is a sufficient condition.

This is a statement about edits of the question **note**. Changing the photograph can also change its visual rank. Changing a library page can change other pages' document frequencies. Neither is covered by this guarantee.

## Checked statements

The eight Lean results cover interval and cut uniqueness, loss after removing a single weighted term, the maximum step with an attained candidate and a last-interval split as hypotheses, invariance under adding a fixed score, composition, winner preservation and the equality example for abstract scores. The mapping between physical edits and shifted spans above is an argument on paper. Lean does not verify the neural reader, file decoder, dynamic program or the correctness of a chosen answer. [Fixtures](../../../tests/test_glyph_concordance.py) compare the implementation to exhaustive interval search and exercise replacements, deletions and insertions, including glyphs whose stored character names disagree.
