# What changes when the operation and operand size are visible?

For these training answers the cheaper end depends on what the reader already knows. Counting from the beginning saved **0.096 bit per answer** without a question. Counting from the end saved **0.194 bit** after grouping the equations by operation and size. Given the answer length, both arrangements have the same optimum.

The [prespecified calculation](bound.md) asks six parallel classifiers to predict pictures, including vacancy. Each uses the empirical distribution at its own position. The table gives the sum of the six minimum expected log losses, in bits per answer. Negative differences favor the beginning.

| Information available | Beginning | End | Beginning − end | Either with length | Bound on absolute difference |
|---|---:|---:|---:|---:|---:|
| None | 14.18082 | 14.27681 | −0.09599 | 11.12391 | 6.50608 |
| Operation | 12.96755 | 13.04676 | −0.07921 | 10.88044 | 4.96883 |
| Operation and operand band | 11.65366 | 11.45926 | +0.19441 | 10.67674 | 1.73775 |

Addition illustrates why grouping matters. With the addition sign alone, counting from the beginning saves 0.15945 bit. Within the short, medium and long bands, counting from the end saves 0.66978, 0.66143 and 0.66614 bit. Pooling bands changes the marginal distribution of the marks at each position. It can reverse the sign even when every band agrees. Subtraction has a fixed answer width within each band, so all three differences are zero.

The excess over the optimum with known length has two terms. Vacancies cost the same in either order. The rest is the information that occupied marks carry about length. For the last row of the table the latter costs 0.31495 and 0.12055 bit. Their difference gives the entire 0.19441 bit. Reversing a fixed-length answer only permutes the six classifiers. A [finite proof and sharp examples](https://github.com/lachlanchen/ImagizedLanguageModel/blob/main/references/answer_edge.md) give the general identity.

## Checks on the teaching material

The [sealed material](material.json) has 589,824 arithmetic draws, including repetitions. Each supplies one English and one Chinese question with the same numerical target. The calculation counts each draw once. There are 338,701 distinct fact families and 1,150,398 distinct printed questions among 1,179,648 presentations. The original and additional evaluations share zero printed training questions or fact families. The additional sample has 768 families and two questions per family. Its answers were excluded from these calculations.

[Independent code](../../../../../../research/glyph_law/agreement/bound_check.py) read the original operands, ten distinct physical pictures and the packed strips. Every strip decoded to the correct integer. The [recount](bound_check.json) recovered both orientations from joint histograms of position and length, across the complete sample, four operations and twelve blocks. All 1,702 comparisons with the [original sums](bound.json) agree within 2 × 10⁻¹⁵ bit. The original includes the two extremal constructions, a fixed-length check and relabelled picture IDs. The count took 2.16 seconds and the independent calculation 0.96 seconds after import, each on a single CPU core. The input assembly took 19.78 seconds. An unavailable CPU affinity stopped the first preparation process before Python started.

These are optima for empirical frequency predictors. The [planned writer](protocol.md) must infer relevant features from the question, receives no operation or band label and always writes the answer in reading order. Its affine predictors can make errors even at fixed length. Whether either gradient improves the writer has to be measured in free replies.
