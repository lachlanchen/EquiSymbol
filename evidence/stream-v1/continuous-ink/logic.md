# What a single continuation step must preserve

[Design](protocol.md) · [Lean source](../../../research/formal/ContinuousInk.lean) · [Eight checked results](proof.json) · [Reader](../../../equisymbol/visual_dialogue/continuous.py)

Consider one reply. An attention row contains the keys and values for one position across the layers of the decoder. Let the current history be the first $n$ rows of a workspace. Updating position $n$ and allowing attention to see the first $n+1$ rows gives exactly the list formed by appending one new row to the history. All later slots are arbitrary.

This local claim extends to a writing loop. The step may examine every earlier position, return a new row with an arbitrary drawing or stop. A reading of that drawing determines the next input. Induction on the remaining decision budget gives both the same ordered drawings and the same final history as repeated concatenation, even if a drawing contains multiple marks or the reading depends on its strokes. Two workspaces agreeing on the used prefix give the same result. This proof assumes that the same deterministic step is applied to the same visible rows. Whether GPU kernels make the same floating point decisions is a separate measurement. The proof does not certify their implementation.

## Counting history writes

Suppose the prompt computation returned $n\geq 1$ rows. A reply of $d$ decisions invokes recurrent attention $m=d-1$ times. Its final decision is never fed into a later step in this reply. The first decision needs no history copy. For $m>0$, count destinations in the key and value history alone.

| Schedule | Row writes after the prompt |
|---|---:|
| Repeated concatenation | $mn + m(m+1)/2$ |
| Fixed storage, no retained conversation | $n+m$ |
| Fixed storage and one final private copy | $2(n+m)$ |

Each count is for an actual history update. The fixed implementation also allocates and initializes a workspace once at setup. For this 28-layer reader with eight key heads, width 128 and two bytes per element, each row represents 114,688 bytes. The workspace of 4,096 rows takes 448 MiB. The Lean bounds show a strict saving in row writes from the second recurrent call without retained history, and from the third with a private copy. Attention still **reads** the relevant history at every step. These byte counts exclude projections, activations, weights, the prompt, graph allocation and memory-system effects. They do not predict the same reduction in latency or energy.

The checked extent lemma applies to every length from 1 through 4,096. Rounding the occupied length up to a multiple of 128 gives the same number of key blocks as the live length, uses less than one extra block and never overflows the workspace. The effective key length still has to reach the attention kernel. Checking bucket sizes alone would allow a wrong result from reading padding.
