# When changing a source position cannot change what the reader sees

Two occurrences of the same character can point to different places on a page. Their glyph images may even be identical. Does a compressed model have to recover the *position* exactly for a reader to see the same reply?

## The draft and the printed answer

The [emitter](../../../../../../../../radial/ilm/second_ink.py) makes its choices after the draft is complete. Each drawing occupies one cell. Replacing it with one cell from the source preserves every later offset by induction on the program. Each original source range and each control, including the end of the sequence, therefore occurs at its original offset. This is the content of `extent` and `plan_unchanged` in the [Lean proof](../../../../../../../../research/formal/StreamRefinement.lean). The caller must use the unmodified draft for feedback. An autoregressive decoder that consumes the replacements can change subsequent actions.

Preserving every original copied image is weaker than preserving the entire illustrated answer. A drawing could change into an *additional* illustration. Mark each output position with its original illustration, or an empty flag for everything else. The marked sequence is invariant exactly when every drawing and its replacement give the same mark (`pictures_iff`). This statement holds for each choice of the image predicate. It is an equality of observed cells. A readable sentence, an accurate caption and a historically correct drawing require separate evidence.

## A sharp test for repeated ink

Give each eligible source position $i$ an independent interval $[l_i,u_i]$ for its logit. Resolve equal scores in favor of the earliest position. Let $a$ win at the lower endpoints. Write $g_i$ for the actual image including its geometry, with any text label removed. Every allowed score vector selects the image $g_a$ **if and only if**, for every $i$ with $g_i \\ne g_a$,

$$l_a > u_i \\quad\\text{or}\\quad (l_a = u_i \\ \\text{and}\\ a<i).$$

For sufficiency, even at its best such a rival loses to the anchor at its worst. For necessity, leave all logits at their lower endpoints and raise only a violating position to its upper endpoint. This is an attainable vector and the rival wins. Replacing images with unique position labels gives the exact address test. Both tests take a single scan after finding the anchor, and a failed test supplies an explicit witness. A failure on the interval box need not correspond to a realizable network output.

For example, three positions show A, A, B with logit intervals [3, 3], [2, 4], [1, 3]. The second A can win. B can only tie the first A and always loses the tie. The printed result is fixed even though its source address is uncertain. Moving B to the first position changes the conclusion.

The theorem `robust_ink_iff` works on a common integer grid, which suffices for any finite collection of binary floating-point logits. The [implementation](../../../../../../../../radial/ilm/ink_margin.py) compares the given endpoints directly. The [exhaustive check](../../../../../../../../tests/test_ilm_ink_margin.py) covers four image patterns and $6^3$ interval choices per pattern on a three-point grid. It compares both claims to enumeration and checks that each witness wins. Other cases cover huge integers, closed ties and invalid bounds.

## Reproduction

From the project root with Lean 4.12.0 and the test dependencies installed, run

```sh
lean --version
lean -j1 research/formal/StreamRefinement.lean
python -m pytest -q tests/test_ilm_ink_margin.py tests/test_ilm_second_ink.py
```

The [axiom report](axioms.txt) covers these four declarations only. The Python implementation, floating-point logits and measured timings are outside the formal model.
