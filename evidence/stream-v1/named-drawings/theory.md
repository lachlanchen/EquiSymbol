# When a short caption list suffices

A request names up to three different drawings in a printed atlas. We want to reject unsupported requests. If a decoder first discards every other string and then rescales, the only remaining string can seem certain even when almost all paths disagree with it.

We use the collapse rule of [Graves, Fernández, Gomez and Schmidhuber (2006)](https://www.cs.toronto.edu/~graves/icml_2006.pdf). A sequence of independent frame draws defines a probability law on lists. A run of identical adjacent labels contributes one occurrence. A blank separates runs. Store two numbers for each list $u$. Let $B_t(u)$ count its paths ending with a blank and $N_t(u)$ the remainder, measured in probability. Initially only the empty blank state has unit mass. Write $P=B+N$. If $u$ is empty or its last member differs from $x$, the exact updates are

$$
B_{t+1}(u)=p_{t+1}(\varnothing)P_t(u),\qquad
N_{t+1}(ux)=p_{t+1}(x)\left[N_t(ux)+P_t(u)\right].
$$

A path ending at $ux$ with final ink $x$ either stayed on the last occurrence or just extended $u$. These possibilities are disjoint. A repeated label with a blank between occurrences requires an extra state in a general decoder. The short lists above are prefix closed, each extension is fresh and a path that has left them cannot return. The six physical label keys require $1+6+30+120=157$ list entries. The remaining probability is never redistributed.

**Decision.** Under the full normalized law, $P_T(u)>1/2$ implies that every other list has strictly smaller mass, with no assumption on its length or repetitions. The implemented decoder sums in binary64 and uses a $10^{-10}$ guard above one half. This is a numerical margin. The proof concerns real arithmetic. The majority rule is sufficient and may reject a genuine mode. The score is internal to the recognizer. It is not a probability of an accurate historical attribution.

A sequence of keys can be copied through two different address systems if each requested key retains its payload. For each key we require exactly one matching visible caption. This condition can fail even for a correct name. We reject the whole request when it fails. Rotation of complete caption and picture rows preserves the copied image sequence, even when none of the payloads has a Unicode reading.

[Lean source](../../../research/formal/NamedDrawings.lean) defines the full weighted path integral and proves the initial conditions, update, normalization, strict mode test and addressed-copy identity. Its internal lists run in reverse. [Proof check](proof.json) uses Lean 4.12 and the recorded mathlib revision. [Tests](../../../tests/test_named_drawings.py) sum every frame path on small alphabets. They also check the case in which the most likely path is all blanks yet the winning sequence contains ink, and the case in which all probability is correctly discarded.
