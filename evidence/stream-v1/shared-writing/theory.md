# What must remain after a reader has looked at a page?

Suppose \(s\) is the whole state of a reader, including its choice of visual weights. Let \(k(s)\) retain the live keys and values, positions and scores. Let \(T(s,c)\) append the address \(c\) read from the last visible decision. Equal states in the following condition refer to the values of the retained data, with no requirements on the addresses of the allocated storage.

A single subsequent program \(U\) preserves all retained transitions exactly,

\[
  k(T(s,c))=U(k(s),c),
\]

if and only if for every \(s,t,c\),

\[
  k(s)=k(t) \ \Longrightarrow\ k(T(s,c))=k(T(t,c)).
\]

**Proof.** Necessity follows by evaluating the same program twice. For sufficiency, choose any preimage for each used value of \(k\) and compute its successor. The implication makes the result independent of that choice. Consequently the program is unique on used values. This existence proof places no bound on runtime. The service has an explicit implementation using a fixed language stack and live cache lengths.

## Visual feedback and stopping

The drawing function receives the retained information and the history of visible marks. It can change the next mark in response to the preceding marks. Reading the new marks either closes the response or gives the next address. Induction on the remaining budget proves identity of the entire mark sequence and the retained terminal state. A stop is visible. The state returned for a follow-up is the state **before** appending that stop. Reaching the limit without a stop yields no state for a follow-up. The theorem also allows a mark to encode the number of tied choices or either of the two stopping signs. An interaction with an external random source is covered only when both executions receive the same draws via the state.

## Which changes to a reader permit sharing?

An owner label can be dropped on the product of all readers and all states precisely when their updates agree at each common state and input. If the only reader-specific operation is selected by the presence of visual positions, then the writing steps obey this restriction. All differences from reading pictures live in each reader's own retained data. An unchanged piece of text can still receive different answers after different images. This is why the initial attention history must remain private.

One may instead limit the domain to attainable states, provided that domain is closed under the decisions in question. A conflicting pair only rules out dropping the label if the same retained state can occur on both sides. With pairwise conflicts, the map from reader to an additional discrete tag must be injective. At least as many tags as conflicting readers are necessary to preserve the full states. This bound concerns representation, with no lower bound on the number of physical programs or model copies. Preserving only final text is weaker.

## Scope of the checks

The [Lean source](../../../research/formal/SharedWriting.lean) and [audit](proof.json) cover ten results, including the 52 allocation buckets. The [prior scratch-space proof](../../../research/formal/ContinuousInk.lean) treats unused storage separately. Neither establishes floating-point equality between two kernels. The [measurement protocol](protocol.md) fixes the hardware checks, crossed conversations, visible interventions and full score comparisons. Prefix and terminal data are compared on actual model calls.
