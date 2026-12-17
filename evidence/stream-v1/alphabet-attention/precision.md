# One probability for a selected shape

[Protocol](protocol.md) · [Audit of the first implementation](precision-144e49b2b7.json) · [Reproduction](../../../research/alphabet_attention/precision.py)

The first training-page check stopped before the first evaluation response. The independent query lookup disagreed with the original posterior by as much as 0.045524. The maximum allowed error was 0.02. All 40,374 centers in this check had the same predicted identity in the two implementations. Thus choosing the same letter is an insufficient test of their equivalence. The original implementation of the tiled kernel was committed in `c2451a0d` and the first run log has SHA-256 `dbb7b1475b78f7f7667087fb6b7b510b3db3ee4d2fe34e9f8e86630020b32ef0`.

A separate examination of the same 32 training requests in both formats located five affected query positions across three images. Each targeted the winning class. For instance the dense probability was 0.99411446, the streamed decision used 0.99411440 and a second contraction for the query returned 0.94859064. The ratio is consistent with a difference of one half-precision step of 1/2048 at scale 96. The largest nonwinning error here was 8.12 × 10⁻⁸ or less.

The revised kernel returns the decision's own probability whenever the question asks for that class. It uses the same width for the remaining class products in both reductions. If the page stays in memory, the original three summary rows stay with it, at twelve bytes per center. The first fixture using the new rule on a retained page revealed that the second query also needs access to this summary. The joint and retained interfaces now pass it explicitly. Unknown positions still contribute zero. No changes were made to the fitted parameters or the tolerances. The check now also requires exact equality between the winning probability and its query lookup, including repeated queries and whitespace.

The first diagnostic ran on the original training materials only. It did not create a set of held answers. Decisions on the application still require the original complete distribution check, unchanged coverage, unchanged answers, and the registered speed and quality comparisons.



The corrected training replay had maximum query error 2.39 × 10⁻⁷, maximum distribution error 2.11 × 10⁻⁷ across the 4,096 full-alphabet checks, and zero changes in the 40,374 chosen identities and proposed slots. The temporary reduction used 16,227,840 bytes for a 960-mark field, compared with 109,570,560 bytes for one dense float32 plane. That ratio concerns one temporary array.
