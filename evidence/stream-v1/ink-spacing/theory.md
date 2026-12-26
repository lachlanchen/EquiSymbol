# An exact geometric bound for reading a strip

[Lean source](../../../research/formal/InkSpacing.lean) · [Axiom audit](proof.json) · [Pixel implementation](../../../equisymbol/visual_dialogue/ink_spacing.py) · [Protocol](protocol.md) · [Controls](comparison.md)

A column includes all four channels at every height. Let $P$ be a column of opaque white. One mark is an ordered list $P^a U P^b$. Cutting $|U|$ columns at offset $a$ and filling the sides with $P$ is the identity. Internal blank columns belong to $U$. Even a zero-alpha stroke retains its colour channels. A single arbitrary dropped column that could be either $P$ or a different value makes a common inverse impossible if everything else stays fixed. The format stores offsets and lengths, never a reading of a mark.

## The patch budget

A width of $c$ merged positions leaves $32(c-1)$ usable pixels. Let $i$ and $j$ be gaps between marks. A line $i\to j$ is allowed when it fits including horizontal gaps and contains no forced break before its end. Give it cost $k$ equal to the largest cell height on that line in units of 32 pixels, rounded up. Store one potential $v(j)$ per prefix. Test

$$v(0)=0,\qquad v(j)\le v(i)+k\quad\text{on every legal line}.$$

These inequalities telescope along **every** layout. If each prefix has an entering tight edge from a smaller index, induction gives an actual layout attaining the bound. Both conditions can be checked without trusting the chosen line breaks. The extra half-row above and below the text and a minimum visual grid give the exact budget

$$c\max\{3,\lceil64/c\rceil,1+v(n)\}.$$

A feasible sheet no larger than any of the width bounds minimizes positions over the tested widths. Secondary choices affect raggedness and the splitting of narrow runs. They cannot improve this area bound. The physical line cost uses the original height even for a small dot.

## When can spacing help?

A full-cell line of width $x$ with $m$ marks and $p$ removable columns still fits an aperture $L$ after adding two-pixel gutters if and only if $2(m-1)\le p+(L-x)$. Where every line passes, the original partition transports to the new layout at the same height. There is no universal strict reduction. Full-width drawings can need more space. At the processor floor of 64 positions no legal rearrangement can strictly reduce the budget.

Lean checks the column result, certificate, transport and obstructions for arbitrary lists and admissible line relations. Physical tests check the correspondence to PNG geometry and enumerate legal partitions for variable-height strips. The mathematics neither certifies the image recognizer nor gives a prediction about translation accuracy. A canonical proof consists of **both** the page and its geometry. A photograph of the page alone need not identify its original side widths.

`python research/check_stream_theory.py InkSpacing --output /tmp/InkSpacing.json` replays the ten results with Lean 4.12.0 and the adjacent ILM mathlib build.
