# Does a reader need the other fields at answer time?

On a long page a value and its heading can fall in different fields of view. The [Page and Local fits](../page-memory/protocol.md) change which fields can communicate throughout learning and reading. Here the **same fitted Page reader** sees the same image and question each time. The only switch is which runs can write to its two memories. Register before either fit. Use no reference labels for choices, observation, scoring-path replay or model selection.

## Four routes

Use Page with the original scan detector, weights, image observations, every candidate, camera routing and exact marks. At each memory either group by the original request or give every window its own group. In order of depth the four conditions are both connections open, only the early one open, only the late one open and both closed. Perform the identical later operations on each intervened state. Conditioning at the second depth therefore includes changes caused by the first switch. The separately trained Local has its own role in the original comparison.

Take all 5,349 shared DocVQA validation questions in the original order. Include unreadable pages, forced declines and camera mistakes. Repeat the original open route as a positive check. Require agreement of every selected answer, its actual mark bytes, location, stop and camera with the previously frozen response. Whenever there is one actual window on the scan route or the camera bypasses the scan network, all four responses must coincide. Check that each slot's contributing weights sum to one and verify physical coverage on scan tensors, including overlapping fields and the repeated question. Failure halts interpretation. Freeze all four responses, source identities and traces before comparing to any reference here. Keep answers, images, intermediate tensors and weights private.

## What changes?

Use the original exact spelling and ANLS. The primary estimand is open minus closed ANLS for questions which used at least two actual scan windows. Use the original document ID as the sampling unit. Take 10,000 paired document draws with replacement, PCG64 seed 301276, percentile 95% intervals, equal question weight in each draw. Report an advantage only for a strictly positive lower limit. A negative upper limit indicates harm. Otherwise leave the sign open.

Also give the full cohort, the established training-disjoint questions, the disjoint multiple-window cases and all other cases. For both scores split the change symmetrically. With 0 for closed, 1 for open and the early switch first, give the early change as \(((v_{10}-v_{00})+(v_{11}-v_{01}))/2\) and the late change analogously. Give the interaction \(v_{11}-v_{10}-v_{01}+v_{00}\), spelling gains and losses and changes of address and raw answer image. These secondary comparisons are descriptive. They test what the fitted reader uses on the observed pages. Overlapping windows can repeat the same marks, so a response change alone does not locate a distant clue.

Use the same single RTX 4090 D for inference, at most 16 GiB host memory, 23 GiB of allocated device memory, one CPU core, no process swap, 60 minutes for collection and 30 for scoring. This follow-up does not alter the Page or Local decision or choose a release. Preserve unsuccessful attempts and the unaltered comparison.

[Mathew et al., DocVQA](https://arxiv.org/abs/2007.00398) · [Original protocol](../document-reading/validation.md) · [Slot equations](../page-memory/memory.md)
