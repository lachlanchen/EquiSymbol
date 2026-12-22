# Finding two separate inscriptions

[Study](protocol.md) · [Lean 4.12 source](../../../research/formal/SeparateWords.lean) · [Checks on 14 results](proof.json)

Suppose two requests have unnormalised log weights \(x_i,y_j\) on a photograph. If the relevant marks cannot occupy the same area, one can condition the product of the two distributions on physical separation. For any positive normalising constant this orders candidates by \(x_i+y_j\) (`product_test`). The constant may vanish when nothing fits. The calculation then has no answer. The assumption about distinct marks requires independent evidence in applications.

**Theorem.** One can recover the exact best ordered pair of nonoverlapping axis-aligned rectangles, including the lexicographically earliest site addresses on ties, with four ordered scans. The work for two lists of total length \(n\) is \(O(n\log n)\) and extra space is linear in \(n\), counting fixed-width comparisons and operations.

For rectangle \(i\) with edges \((l_i,t_i,r_i,b_i)\), the allowed partners satisfy at least one of

\[
r_j\le l_i,\qquad -l_j\le -r_i,\qquad b_j\le t_i,\qquad -t_j\le -b_i.
\]

This is `four`. A touching edge has zero area. In each ordering by the left-hand value, the feasible list for that inequality is a prefix. Rank the second request by descending score and ascending site address. Store the best rank in each nonempty prefix. The invariant follows by induction from `single`, `insert_best` and transitivity. Binary search finds the four endpoints. Taking the best second rank over them resolves every partner comparison for this first site. Duplicates across faces cannot change a maximum. Now compare one sum for each first site that has any partner. The `transfer` and `certificate` theorems prove that beating the prefix winners suffices, including ties. The candidate must itself be feasible. The four lists also certify impossibility (`impossible`). If the two ordinary decisions already fit, `independent` justifies returning them immediately.

The code uses finite IEEE binary64 logits. Rounding to nearest is monotone. Every exact maximum therefore lies among the pairs whose **rounded** sums attain the largest rounded sum. The implementation breaks any such tie by adding the original dyadics exactly before comparing site indices. These floating-point and sorting details are checked separately in Python. The formal statements concern the order over reals.

**A limit of separation.** Let both references cover exactly the same region of area \(T>0\). Let a disjoint pair of returns intersect it in areas \(x,y\), with joint convex hull areas \(X,Y\) for each return and its reference. Then \(x+y\le T\), while \(X,Y\ge T\). Passing the half-hull test twice requires \(X\le 2x\) and \(Y\le 2y\). Hence \(X=Y=T\) and \(x=y=T/2\) (`no_room`). If one success is strict, the other must fail (`margin`). Two adjacent unit squares on the same two-by-one reference reach equality (`boundary` checks the numerical constraints). This argument does not apply to a pair of different regions merely because they overlap. The model sees neither region at decision time.
