# Which differences can a page reader forget?

[Open-page experiment](protocol.md) · [Lean 4.12](../../../research/formal/OpenSheet.lean) · [Five checked results](proof.json)

Consider two illustrated pages. Their transcriptions agree. One has the seal form for water and the other has a different historical drawing in the same position. If the only question is about a printed date, the two pages may have the same answer. If the question asks for that precise drawing, the reader has to keep the difference somewhere.

Let $F(p,q)$ be the required answer to question $q$ on page $p$. The answer may be a stopped stream of visible marks. A state $s(p)$ computed before seeing the question suffices for every request exactly when

$$s(p)=s(t)\ \Longrightarrow\ \forall q,\ F(p,q)=F(t,q).$$

Necessity follows by decoding the same state. For sufficiency, choose any page giving the state and use its answers. For a finite problem the smallest number of distinct states is $|\{F(p,\cdot):p\in P\}|$. The response functions themselves attain that count. This construction says nothing about the time needed to compute them.

As a consequence, if any cell of a freely varying page can be requested verbatim, two pages can never share a state. It suffices that one of the permitted requests distinguishes them. Even if each answer is a single mark, $n$ independent cells drawn from $a$ alternatives require $a^n$ possible states. This counts everything accessible at delivery, including any retained page. A small predictor can still indicate a location if it has a separately addressable source.

For an exactly causal reader whose state transition includes positions, folding over a page and then over a question equals folding over their concatenation. Every fork of that state sees the same prefix. The proof assumes a fixed deterministic transition and excludes any image processing that already depends on the future question. Real kernels can round differently at a split. The test therefore compares the entire paths as well as their delivered marks and task scores.
