# Which unseen letters have determined scores?

Consider one frame of the [line camera](../../../equisymbol/letter_parts/eye.py), at one fixed value of its hidden vector. For a base $b$, a group of combining signs $m$ and blank $0$, let

$$L_{bm}=\log P(b,m)-\log P(0)=U_b+V_m-W_0.$$

The denominator cancels even when only a subset of all possible combinations is legal. Treat the bases and mark groups as vertices on opposite sides of a graph. Each seen letter gives one edge. Put $U_b-W_0$ on a base and $-V_m$ on a mark. The score of a letter relative to blank is the difference across its edge.

**Identification.** The known edge differences determine a missing score exactly when the two endpoints are connected. Along a path the differences telescope. If the endpoints lie in separate components, shift all potentials in the component of the base by one. This leaves every known difference unchanged but adds one to the missing score. The construction concerns the log ratios at a frame. Absolute probabilities can change because the denominator changes.

**Error propagation.** If two such heads differ by at most $\epsilon$ in each observed log ratio at the frame, they differ by at most $d\epsilon$ across a path of length $d$. In the three-edge case $L_{ü}=L_{u}-L_{a}+L_{ä}$. The factor three is sharp. Give the missing base potential $3\epsilon$, all other bases $\epsilon$, its missing mark group zero and all other groups $2\epsilon$. Against a head with all potentials zero, every other edge differs by at most $\epsilon$ while the missing edge differs by $3\epsilon$.

## What the actual training sequence supplies

The [counting code](../../../research/letter_parts/connections.py) reread the 18,874,368 positions drawn from real sentences. These supply 246 distinct forms. All six missing combinations have distance three, even before adding the separate balanced character practice. Among three-step paths through plain forms, the table gives the one with the most examples on its least frequent edge. Repeated windows count each time.

| Missing | Add | Subtract | Add | Least frequent | Such paths |
|---|---|---|---|---:|---:|
| ó | o | a | á | 69,709 | 15 |
| ü | u | a | ä | 35,656 | 7 |
| à | a | i | ì | 17,459 | 5 |
| ả | a | u | ủ | 14,711 | 5 |
| ế | e | a | ấ | 21,142 | 2 |
| ợ | o | u | ự | 7,943 | 1 |

A score for a printed letter may depend on the other marks in the picture. The identity compares the scores for several candidate readings **at the same frame**. It gives no bound on the quality of the features at a new image. Combining signs can shift, widen or merge with a base. Comparing the actual errors on new pages tests how well the restriction works.

[Lean source](../../../research/formal/LetterParts.lean) · [Seven checked declarations](kernel.json) · [Counts and paths](connections.json) · [Frozen course](batches.json)
