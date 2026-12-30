# How much of a page does a quotation require?

A reader may propose the same printed form for a faint letter and a dark one. Recovering the original by drawing the proposal twice would destroy information. Keep both the proposed stream and a map back to the picture. What can be deferred?

## A lower bound for adaptive reading

Fix the positions, the optical proposal and the questions or other external inputs. Let $x$ be an array of independently variable source pixels with at least two possible values per site. Each request $i$ has an area $A_i$. The return $C_i(x)$ is equal to $C_i(y)$ **if and only if** the two images agree throughout $A_i$. An exact lossless cut has this property. A greyscale projection of an RGB source in general lacks it.

Write $T(x)$ for the transcript of a finite deterministic reading, including its requested addresses and returned cuts. The reader can choose the next address after seeing earlier cuts or decide to stop. Let $U(x)$ be the union of the areas it actually requested. Then

$$
T(x)=T(y) \quad\Longleftrightarrow\quad
x|_{U(x)}=y|_{U(x)} .
$$

It suffices to follow the path taken on $x$. Indeed, agreement on the first area gives identical first cuts and selects the same continuation. Apply the argument to that continuation. Conversely, equal transcripts include every one of those returned cuts. This gives the equivalence by induction, including early stopping. Values outside the union may be filled arbitrarily without changing the transcript.

A second reader is free to query individual pixels in a different order. Suppose it must report the complete first transcript correctly on every such image. For each $p\in U(x)$ it has to query $p$ on $x$. Otherwise changing that pixel alone would preserve its path, despite changing the required transcript. Consequently the minimum cost in *distinct pixels* with nonnegative prices $c(p)$ is

$$
\sum_{p\in U(x)} c(p).
$$

A cache reaches it. When an area is requested, read only the pixels outside the set retained so far and add the whole area to that set. This schedule visits exactly the required pixels once each, even when requests overlap. The [eight Lean results](../../../research/formal/DeferredInk.lean) and their [axiom inventory](kernel.json) cover transcript equivalence, arbitrary padding, the alternative-reader bound and this schedule.

## What applies to a camera

The [implementation](../../../equisymbol/quick_reading.py) freezes a photograph, chooses the same physical aliases and keeps all new shapes at their addresses. In the second stage, the reader can use the proposal to decide which cuts to request. A user can still retrieve every mark, including after a follow-up. Repeated crops can reread the same pixels. The implementation uses ordinary rectangular cuts from memory and claims no optimality in unique access or processor time.

The theorem concerns lossless access given a fixed index. The initial camera sees the whole picture, and an optical result can itself constrain the underlying pixels. The independence hypothesis would be wrong if the lower bound were applied to arbitrary inference from those features. There is no bound here on the cost of realising the index, recognising the scene or getting a question right. The [paired test](protocol.md) measures the actual effect on the complete answer path.
