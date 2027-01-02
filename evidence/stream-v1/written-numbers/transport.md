# Does a written calculation survive a change in the quantities?

The [primary comparison](protocol.md) credits a correct number with the requested formatting and stop. Even verifying every equality need not show that the writer used any particular number on the page. A numerical literal such as 24 might be a fixed conversion factor, the third printed quantity or the result of an earlier line. If all three happen to be 24, they are indistinguishable in this answer.

We will ask a separate question about the visible calculations. For a family of four problems, can we recover a single procedure from the writer's first three strips that unambiguously determines what the fourth strip would say? Repeat with each member held out in turn. This is a retrospective test of already recorded actions. No procedure enters model training, inference, answer selection or correction. Keep the primary scores and release criteria unchanged.

## Input and procedure

On all 100 main GSM-Symbolic families use the four recorded instances in publisher order. Examine the Work format, frozen and trained, typed and pictured separately. Keep all 400 held-out calls in each denominator. Use exactly the numbered list obtained by the [source diagnostic](scoring.md) **from the glyphs the writer received**. The printed original is available only for the separate measurement of conservation. Count a missing camera observation as unavailable. In a trial, neither the target number nor the withheld written answer can determine which rule to replay.

Require three complete strips passing the local rational checks, including equality of the final result to the last displayed calculation. Require the same number of visible input quantities across all four, including repetitions in reading order. Parse each of the three sets of left sides into ordered expression trees. Ignore redundant parentheses, retain binary and unary operators, and treat each unsigned numeral as a leaf. Keep numerical value rather than decimal formatting. Require identical tree shapes across the three. Require at least two distinct computed final values in these three examples to rule out a constant response.

A procedure assigns each leaf in each tree a single reference shared by the three examples. Its possible references are any numbered input column, any previous equation result, or a fixed nonnegative rational literal when the three operand values are identical. Include *all* compatible choices. Multiple uses are permitted. There is no inferred match to words and no extra primitive operation.

Replay on the held input in order. Require the same value for every compatible reference at every operand site, retaining ambiguities even if a later calculation could mask them. Treat the first ambiguity, an undefined division or a missing reference as a failure to reproduce a unique, fully defined calculation. A successful reconstruction specifies every operand, intermediate result and final value. Compare with the model's own held-out strip and independently with its reference number. Do not silently replace an output.

## Report

For each arm count eligible sources, locally consistent triples, common structures, varied examples, complete references, successful unique replays, correct replays, correct written results, agreements on the result, agreements on the entire numerical calculation, and correct full agreements. Separate no-match, ambiguity and division failures. Count families with all four correct full agreements. Also report unmodified model correctness over all 400 held calls. Keep per-question material and answers private. Record counts, digests, kernel checks, and independently compare the reference rule to enumerated assignments on bounded examples.

A transferable *record* is compatible with more than one internal computation. This test cannot establish a causal explanation, and a useful solution can fail if the form changes, a number is expressed in words, an implicit constant changes, steps are combined, or the problem admits several solutions. Four related instances do not constitute generalisation to a new family.

Run after [all answer checks](check.json), using a single CPU core, at most 4 GiB of host RAM and no swap, under 30 minutes and 128 MiB of extra files. Do not add model calls. A result with no supported transfers remains a result.
