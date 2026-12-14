# Can a crop lose a stroke?

An earlier [short-line reader](../open-print/one-sign/layout/crossings/) recognised that eight photographs contained multiple drawings, yet produced the right number of positions on just three. The [new reader](../open-print/one-sign/layout/crossings/runs/design.md) separates estimating the number of drawings from choosing boundaries. A cut can pass through a stroke even if it loses no pixels. These two questions require different tests.

For a width \(W\) along the chosen axis, let \(d>0\) be the minimum interval and \(n\) the predicted number of interior cuts. Let \(F_i(j)\) denote the learned score for cut \(i\) at \(j\), minus its local penalty for separating occupied pixels. Store a score and the preceding position for each possible end. When a row is complete, scan it once from the left. Keep the earlier position on a tie. For the next row and cut \(j\), look up the best end through \(j-d\). If \(B_i(t)\) denotes the best value for \(i\) cuts ending at or before \(t\), this gives

\[
 B_0(t)=0,\quad B_{i+1}(t)=\max_{d\le j\le t} A(B_i(j-d),F_i(j)).
\]

Infeasible predecessors are omitted. The result comes from \(B_n(W-d)\), leaving room for the last drawing. The [implementation](../../../radial/stream_run_camera.py) takes \(O(nW)\) comparisons and stores \(O(nW)\) predecessor indices. Enumerating every legal partition takes \(\binom{W-(n+1)d+n}{n}\) trials.

The [formal result](../../../research/formal/StreamInkRun.lean) uses these assumptions.

* Once the axis and count have been chosen, each cut's contribution depends on its position and rank. A cost depending on the content of the entire preceding crop would need another recurrence.
* For a fixed new score the accumulator \(A\) preserves weak order in the previous score. Real addition has this property. The proof permits ties introduced by rounding. Its conclusion concerns the specified accumulator. The theorem does not certify a particular machine's arithmetic or require two tied paths to have the same crop.
* Each source column has one owner. Along the chosen axis, a returned interval includes its left edge and excludes the next one. The last interval ends at \(W\). Thus cutting and reassembling the **original** pixels along this axis preserves their positions, even for a bad cut. Resizing each crop into a feature tensor alone would lose this property.

The Lean kernel checked ten statements, including feasibility, global optimality, minimum interval width and exactly one owner per pixel coordinate. See the [axiom replay](ink-run.json). The [tests](../../../tests/test_stream_run_camera.py) also compare the executable search with complete enumeration and reassemble horizontal and vertical RGBA inputs. Predicting a count or reading a historical character is an empirical task.
