# Overlapping marks on a small reader

[Model](../../../equisymbol/portable_lines/) · [Proof](../../../research/formal/PortableRuns.lean) · [Lean check](kernel.json) · [Paired tests](../../../tests/test_portable_lines.py)

Suppose a question contains *ana* twice and the document says *banana*. There are two matching starts in the document. The question feature asks whether the pattern occurs anywhere. It should be one. Each matching document window asks whether some question pattern can be read there. It should also get one. Counting all paths would give the wrong answer in both directions.

The [workstation implementation](../../../equisymbol/visual_runs.cpp) admits a probability distribution over the readings of each mark. A hard line camera has already made its choice at the interface to the interval reader. This simplifies two operations exactly.

## One start at a time

For a length-$k$ query pattern $u$ and page window $v$, define

$$ L(u,v)=\prod_{r=0}^{k-1} [u_r=v_r]. $$

Use disjoint tags for unread marks on opposite sides, since the portable reader makes no equality claim for these marks. The product is the indicator of equality of the complete runs. At most one **distinct** query run can equal $v$. The sum of $L$ over the image of the pattern map therefore equals the indicator of a nonempty match. The first three theorems establish both steps for any finite index set.

## All starts together

Write $v_j$ for the probability of no earlier hit, with $v_0=1$. A soft reader accounts for the possibility that a first occurrence and a later occurrence overlap. Let $B_j$ contain proper positive shifts up to $j$, let $c_{jd}$ be the probability of each remaining tail and let $\ell_j=\max(0,j+1-k)$. Its update takes the form

$$f_j = \min\left(v_j, \max\left(0, v_{\ell_j} L_j
-\sum_{d\in B_j}(v_{j-d}-v_{j-d+1}) c_{jd}\right)\right),\qquad
v_{j+1}=v_j-f_j.$$

On a hard reading $L_j$ is binary. Until a matching window occurs, every prior $v_i$ is one, so all correction terms vanish. At the first hit the new term is one. After that, the outer minimum forces every new term to zero. The proof works for arbitrary real tail coefficients, arbitrary sets of proper shifts and any lag no greater than the current index. The sum of all first-hit masses is exactly the Boolean feature.

The portable kernel can therefore set the start and end flags on both sides whenever it sees a run of length 1, 2, 4, 8 or 16. It needs neither a table of fractional match probabilities nor a first-hit buffer. Repeated writes are idempotent. This argument assumes hard input at the matching step. It gives no guarantee that the preceding camera has read a word correctly, that reducing weight precision preserves decisions, or that the full reader can use this simplification on a soft field.

The numerical test compiles the actual WebAssembly feature kernel with an inspection entry point. It compares every value in all 18 geometry channels against the original native recurrence on 900 short binary cases, four maximum-length constant cases, a periodic example and 64 random pairs including unread marks. All 969 match byte for byte. Separate tests check that the ordinary WebAssembly module has no imports and that confidence intervals resample whole paragraphs.
