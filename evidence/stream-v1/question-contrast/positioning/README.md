# The ink at a join belongs to more than one letter

[Positioned glyphs](../../../../equisymbol/visual_dialogue/positioned.py) · [Lean proof](../../../../research/formal/InkJoins.lean) · [Kernel check](proof.json)

Two nearby glyphs may cover the same pixel. A renderer can saturate there. Summing two independently painted crops can make a stripe darker. Drawing the crops one after the other can also leave a seam. Cutting between them may divide an Arabic ligature or detach a mark from a Thai vowel.

For text, shape the complete paragraph, keeping both its coverage and the coverages of its shaping clusters. Make a cut only at a grapheme boundary which is also a cluster boundary. At one pixel let $t$ be the paragraph value between zero and 255, measured as ink on paper. Let $g_i$ be the individual cluster values, $q=\sum_i g_i>0$ their sum and $u_i=\sum_{j\leq i}g_j$ the prefix sum in logical order. Return glyph $i$ with its position and coverage

$$
 A(u_i)-A(u_{i-1}),\qquad
 A(u)=\left\lfloor\frac{2ut+q}{2q}\right\rfloor.
$$

An uncovered point must have zero target ink. Flag any violation.

**Exact reconstruction.** Every difference is nonnegative. Zero coverage receives zero. The differences telescope from zero to $t$. At every prefix the integer coverage differs from its proportional value by at most half a grey level. This is the best possible uniform bound. With a single unit of ink and two equal contributors, no integer prefix can be closer than half. Coalescing adjacent shares also leaves the total of that interval unchanged.

The input to the reader is reconstructed from the positions and the anonymous grey rectangles. Font names, code points, shaping labels and the complete reference image are unnecessary after this conversion. This is conservation of rendered intensity, not evidence for uniquely recovering character names. Overlap, hinting and shaping restrict any interpretation of isolated crops as independently rendered letters. The proof concerns integer arithmetic. The runtime separately checks reconstruction against every shaped paragraph.
