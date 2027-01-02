# Which details of an unnamed drawing reach the reader?

A passage contains two unknown symbols, in the order △, ◇, △. A question includes ◇. The four temporary addresses are 0, 1, 0, 1. Replace the shapes everywhere with two different drawings and keep all ordinary letters in place. The reader sees the same addresses. It can still return the new diamond substitute by writing 1. It has no direct evidence about the interior strokes of either drawing.

[Experiment](protocol.md) · [Implementation](../../../equisymbol/open_quote/pages.py) · [Proofs](../../../research/formal/OpenQuote.lean) · [Lean 4.12 audit](kernel.json)

## Temporary addresses

Take the sequence of unregistered images in the passage followed by the question. Each image comprises its dimensions and all four colour channels on the reading plane. Keep the original crop separately. Let $d_i$ be the earliest position with image $x_i$, counting from zero. Give it address

$$k_i=\left|\{j<d_i:d_j=j\}\right|.$$

The set consists of the first appearances before this one. Moving from one first appearance to any later one strictly increases its size. Thus $k_i=k_j$ exactly when $x_i=x_j$. Moreover two sequences have identical address streams through position $n-1$ exactly when every pair of positions in that prefix has the same equality relation in both sequences. The reverse direction follows because the equality relation determines every $d_i$ in the prefix. These are the statements `index_same` and `complete`.

With 128 available positions the writer can keep addresses below 128 and must mark later ones unavailable. No unavailable image can be mistaken for a retained one. The unavailable images can share a code with each other. Any injective substitution of anonymous images that keeps them outside the ordinary alphabet still preserves the entire bounded sequence. The result holds even if the passage overflows.

For fixed ordinary letters and field boundaries, any deterministic calculation using those addresses returns identical decisions after that substitution. It includes choosing among repeated occurrences. Reading the decisions through the substituted table returns the new images at the same positions. The proof of `replay` concerns a calculation on addresses. It assumes the reported order, equality test and deterministic execution. It does not check a camera, a hashing implementation, a processor or the text of an answer. The [planned replacement test](protocol.md) checks the actual implementation separately. Two different scans of the same character can have unequal pixels.

## What can five thousand parameters learn?

Consider one fixed hidden vector $h$ and one fixed set $S$ of legal local signs. Let $v_i$ denote the fixed directions of a regular simplex. The [shared output weight](../../../equisymbol/open_quote/model.py) is a common centre $c$ plus a positive radius $a$ times $v_i$. A shared bias $d$ gives each local score the form

$$s_i=b+a u_i,\qquad b=h^\top c+d,\quad u_i=h^\top v_i.$$

Neither the common offset nor the radius can change the order of two local scores at this hidden vector, even at a tie. Both can change the competition with ordinary letters and stopping. Let $Z$ be the sum of the exponentiated legal scores outside $S$ and $T=\sum_{i\in S}\exp(a u_i)$. For $Z,T>0$ the aggregate probability assigned to the local signs is

$$p=\frac{\exp(b)T}{Z+\exp(b)T}.$$

For each $0<p<1$ there is exactly one offset giving that mass at this state,

$$b=\log\frac{p Z}{(1-p)T}.$$

There is no such freedom when $S$ is empty. A single learned centre and bias also cannot prescribe arbitrary offsets independently at every hidden vector. The input rows influence $h$ through the rest of the network, so their training can change the ordering of local outputs across runs. The identities describe real arithmetic. They place no lower bound on prediction accuracy.

At width 2,560 two centres, two log radii and one bias require 5,123 adjustable numbers. Two unconstrained tables with 128 rows and a separate bias for each local output require 655,488. The shared version also stores 327,680 fixed floating point values and constructs full rows at inference. The ratio of adjustable parameters applies only to these new rows. The backbone, its earlier training, the visual reader, the cost of scoring actions and the per-request image table all remain.
