# Which marks does a drawing require?

The [reader](../../../equisymbol/visible_pdf.py) compares the original PDF rendering with an in-memory rendering that omits text. Let $D$ be the changed pixels. A change of at least 24 on any of the three 8-bit colour channels counts. The page provides a finite list $C$ of proposed footprints $F_i$. A candidate explanation $A\subseteq C$ allows arbitrary occlusion. Its cost $m(A)$ counts the pixels of $D$ outside the union of its footprints. Multiple explanations of the same picture can have the same cost.

For each candidate put $e_i=|D\cap (F_i\setminus\bigcup_{j\ne i} F_j)|$. With the full candidate list in place, the effect of omitting one candidate and the test for necessary presence are

$$m(C\setminus\{i\})=m(C)+e_i,\qquad
(\forall A\subseteq C,\ m(A)\le b\Rightarrow i\in A)\ \Longleftrightarrow\ b<m(C)+e_i.$$

Indeed, the full list with $i$ removed is the cheapest explanation that omits it. Provided $b\ge m(C)$, the result has a nonempty domain. The minimum budget $m(C)$ already absorbs all changes outside the proposed boxes. Increasing it by one more pixel still forces every box with two or more exclusive changes.

For a set $S$ of accepted marks, each with at least $t$ such pixels, any explanation $A$ satisfies

$$t\,|S\setminus A|\le m(A).$$

Each omitted mark charges its exclusive changes to the unexplained pixels. Two different marks cannot charge the same pixel. A partial count in a smaller interior rectangle remains a valid lower bound. On the page, the reader counts exclusive changes in that interior and requires at least two. It may also decline marks with an unsuitable orientation or geometry. The proof applies to this subset without requiring the rule to find all the forced marks.

These are statements about pixel cover. If the true painted set fits this footprint model and error allowance, the same bounds apply to it. A changed shape can still carry a bad Unicode proposal. A text-removal pass can affect a graphic. Boxes can extend beyond the ink, collide or omit part of it. The reader retains the original pixels with separate page coordinates so that the selected digits can be checked.

The [Lean source](../../../research/formal/VisibleChange.lean) proves monotonicity, the price of omission, the equivalence, disjointness and the false-selection bound. The [kernel record](kernel.json) gives the source and library digests for all five declarations. The PDF parser, rendering and glyph identities fall outside those proofs.
