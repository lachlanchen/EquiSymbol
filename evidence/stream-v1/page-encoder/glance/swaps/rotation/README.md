# When every drawing plays every role

Two original questions about one pictured passage must retrieve two drawings among four. Two other sites carry equally unfamiliar marks. Over four rotations, each drawing occupies each site once. Complete recovery requires returning the correct anonymous source cell for each of the eight requests. A reader that ignores the question can win at most one of the two requests on a page.

The [128 passages](sources.json) are from an earlier MLQA comparison. Their questions were screened against the earlier 180 exchange cases. The 1,024 disjoint, unassigned HUST-OBC signs came from an earlier camera study. None of their thumbnails matched the printed or illustrated training banks in the [exchange continuation](../). The study changes the assignments, reusing underlying text. It tests whether a selected original can be returned without identifying the historical sign.

| Condition | English exact, of 512 | English all eight, of 64 | Chinese exact, of 512 | Chinese all eight, of 64 |
|---|---:|---:|---:|---:|
| Original checkpoint | 43 | 0 | 1 | 0 |
| Ordinary text repeated | 19 | 0 | 3 | 0 |
| Exchange, mean loss | 345 | 16 | 74 | 0 |
| Exchange, largest loss | 380 | 23 | 90 | 0 |

Giving equal weight to each language, the mean gained 12.50 percentage points over repeated text (95% paired article interval +7.81 to +17.97). The largest loss gained 17.97 points (+12.50 to +24.22). Both comparisons also passed against question erasure, which left zero complete cases. Eight articles improved and one regressed between the two exchange models, a difference of +5.47 points (+1.56 to +10.16). The [registered comparison](design.md) passes. Every complete gain came from the English half.

## Position and extent fail separately

For the largest loss, 394 of 512 English selections began at the right address and 478 had the right length. In Chinese the corresponding counts were 156 and 169. Only 90 had both. The Chinese reader missed the start in 356 requests and got the start right but missed the end in 66. A change to output length alone could therefore recover at most 66 additional exact selections if the start stayed fixed.

| Intervention | English complete, mean / largest loss | Chinese complete, mean / largest loss |
|---|---:|---:|
| Two drawings | 32 / 34 | 0 / 0 |
| Four drawings | 16 / 23 | 0 / 0 |
| Four two-cell groups | 11 / 15 | 0 / 0 |
| Initial answer cell replaced | 11 / 13 | 0 / 0 |

Each entry has 64 articles. The number of required selections differs across interventions. On the first-cell intervention the edited answer retains its original extent. The [score report](result.json) includes individual cases as counts, erasures and paired resampling with 10,000 draws. The [four-reader release](freeze.json) took 49.98 seconds on one RTX 4090 D. [Replay](audit.json) checked 818,126,560 legal scores, all 24,576 answers and 366,262 returned cells. Both prediction and replay used zero swap. The original source material and individual assignments remain private.

The cross-language mean hides a strong asymmetry. This finding motivates testing separate, independently sourced passages before changing the default. Even a correct question-conditioned position policy can succeed while ignoring the identity of the sign. None of these scores measures the meaning of the drawing.
