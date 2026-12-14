# Four possible answers on the same page

The [reservation](sources.json) contains 128 two-question articles, evenly split between English and Chinese. It uses [earlier mixed-print paragraphs](../../../questions/) with new image assignments. No question matched one of the earlier 180 substitution cases after removing whitespace and folding case. These comparisons reuse the reading benchmark.

| Passage screen in order | English | Chinese |
|---|---:|---:|
| Original | 188 | 325 |
| Ambiguous answer interval | 35 | 106 |
| Answers without a gap | 0 | 1 |
| Answer already shown in question | 3 | 5 |
| Fewer than two eligible distractors | 0 | 1 |
| Eligible | 150 | 212 |
| Sampled | 64 | 64 |

All 1,024 source forms survived the [thumbnail and overlap checks](../../../../../../research/reserve_stream_rotation.py). Each comes from an unassigned HUST-OBC image in the [second camera set](../../../../open-print/one-sign/layout/crossings/runs/orientation/pitch/mass/). None had identical measured ink to the earlier printed or illustration bank. No two became identical under reduction. This checks pixels, leaving possible variants of related signs. Each passage has eight distinct anonymous drawings. There are 6,144 requests per reader, including the erased questions. No picture, private text or individual answer from this collection is distributed here.

For a fixed question, every sign visits every position in the four-way intervention. A rule choosing the same sign regardless of its position can earn at most one success in four rotations. For a single page a reader choosing the same answer regardless of the question can win at most one of the two. More generally, the number of distinct predicted drawings bounds the number of hits when all the desired replies differ. Conversely, **a question-conditioned rule could find the right address before inspecting a single new drawing** and then return those pixels correctly in every rotation. The upper bounds and this construction are included in the [formal check](../../../../theory/rotation.json) with [Lean source](../../../../../../research/formal/StreamRotation.lean). A correct copy would show successful binding to location. The test cannot show historical decipherment.

[Sampling and decision rules](design.md) · [Joint reader](../../../../../../research/emit_stream_rotation.py) · [Independent interval and input replay](../../../../../../research/audit_stream_rotation.py) · [Scoring](../../../../../../research/grade_stream_rotation.py)
