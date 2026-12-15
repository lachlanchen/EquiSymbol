# Matching the instructions and preserving their ink

A typeset instruction and its photograph can contain different rasters at the same position. Write \(a(i)\) for the observed cell, \(b(i)\) for the primary print and \(v\) for a fixed map on rasters. The reader predicts a position and a plan together. It can inspect every cell.

For exact normalization let \(R\) relate each secondary cell to its primary rendering. Include each primary cell paired with itself. A map satisfying every pair exists exactly when any two targets of the same observation are equal. Necessity follows by evaluating a function at the same argument. For sufficiency choose that unique target, leaving other observations unchanged. The compiler retains the identities and drops conflicting assignments. Every chosen representative is then fixed. Thus \(v(v(x))=v(x)\).

If \(R(a(i),b(i))\) holds at every position, the reader receives the **same entire input** as on the primary page. For any deterministic function \(f\) on the stream,

\[
 (j,\pi)= f(v\circ a) = f(b).
\]

The response starts with \(a(j)\). Moving to another covered font can therefore change the pixels in the answer while preserving the predicted position and all subsequent choices. A full-page model need not be decomposed into independent character predictions for this argument. The maps in the proof are mathematical functions. Agreement of finite-precision runtimes and of the saved images is checked separately.

The collision test for a complete task is less restrictive. An answer can be recovered from the whole observation exactly when it is constant among histories with the same observation. Conflicting local glyphs can still have distinguishable neighbours. Even a unique primary glyph does not imply a correct semantic answer.

[Five Lean 4.12 declarations](../../../../../research/formal/PrintProjection.lean) · [Kernel audit](axioms.txt) · [Byte-level checks](../../../../../tests/test_visual_faces.py)

The physical implementation checks all 1,024 ink bytes of each candidate, after requiring 32-by-32 geometry, opaque alpha and equal colour channels. It retains the observed cell separately. Only ordered decisions use the normalized rendering. The [compilation receipt](preparation.json) includes eight ambiguous secondary shapes. This map cannot be assumed to cover scans, arbitrary scaling or different fonts.
