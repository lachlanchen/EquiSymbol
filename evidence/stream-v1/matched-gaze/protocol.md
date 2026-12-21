# Does the second look belong to this question?

[Original field](../reading-field/protocol.md) · [Choice of area](../optimal-view/protocol.md)

A good part of a page can help many readers. A comparison against a central crop cannot tell whether the question guides attention to the part it needs. We test that dependence while holding the page, all the questions and the full collection of selected crops fixed.

## Timing and scope

The original 8B and 2B answers have been written. Their audits and the experiment on the area of the second view are incomplete. No validation answers or scores have been used to design this test. It is a new control on those images, with no further training, model selection or change to the earlier criteria. The prior training measurements, including the number of answers wider than the fixed view, are known.

## Exchange the crop on the same page

Use every question on the 500 InfographicVQA validation images, including pages with a single question and exchanges that do nothing. Keep the 8B model, the fixed rectangle and the variable rectangle of the two registered studies. For each image, sort its questions by the hexadecimal SHA-256 of the UTF-8 string formed by joining “reading-field”, “1200415”, the RGB digest and the decimal source index with one slash between fields. Break ties by source index. Each recipient receives the crop at the next question in this cyclic order. A singleton keeps its crop. Both conditions use the same rotation. No answers, predicted text or question similarity determine this order.

Give the writer the original overview, **only** the donated rectangle from the same RGB page and the original recipient question. The donor's question, reply and location scores are unavailable to the writer. Preserve the original image order, resolution rule, instructions, precision, stopping and complete mark paths. Verify the request tensor hashes for every intact view. One previously committed answer may be reused only for the identical input tensors and the same crop from the same photograph for this recipient. A second identical call in the same turn can share the preceding response. Preserve the exact physical counts and timings. Before opening any validation reference, verify all physical crops, input addresses, the within-page permutation and the new response archives. Keep all materials private as before. Use the prior independent scoring checks for the two intact answers.

## Direction and scale

The primary comparison is mean question-weighted ANLS of **Fixed with its own crop minus Fixed with another question's crop**. Repeat separately with Variable. Require a strictly positive 95% lower limit to claim evidence of an advantage for that assignment. Use PCG64 seed 1200415 and 10,000 paired draws of whole images, retaining all their questions. Include exact, stopping, changed crop and changed reply counts. Report the two effects separately. Also report the within-page rescaling by $(n-1)/n$ for a page with $n$ questions. Under uniformly random circular order it estimates the advantage against a donor chosen independently on that page, including the recipient. There is one fixed rotation here. The intervals vary the pages and keep their rotations fixed.

The assignment test is narrower than an improvement over uniform reading. It measures the value of matching a visual message to a question. The crop can change the writer's behaviour through its appearance, shape or implicit cues even if it contains no answer. An advantage does not prove that the selected image explains the reply. The test cannot independently justify introducing an extra view in the public application.

Use one RTX 4090 D, one host processor, 20 GiB of host RAM for model work or 8 GiB for verification and scoring, no swap. Limit prediction to six hours and each CPU stage to 90 minutes. Publish the design, methods, aggregate counts, uncertainty and file digests. The public table illustration is separate.
