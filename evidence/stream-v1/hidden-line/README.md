# Reading five amounts from one receipt

A 6.07M-parameter reader reported 449 of 500 fields correctly on 100 test photographs, including 158 correct reports of absence. It read 291 of the 326 printed amounts correctly. For 289 of those fields it also pointed to the right place. The [paired 8B reader](../amount-reader/) returned 404 correct fields when asked for a record and 420 when asked five separate questions. Its corresponding counts for present amounts were 296 and 286. Absent amounts account for much of the small model's advantage. These are repeated evaluations on CORD v2, with an established field inventory and local data terms.

## Does predicting one site from the rest of the page help?

The [registered test](protocol.md) used three fits on 800 training receipts. The same 57,600 photographs, including repetitions, were presented in the same order with the same masks, 16 per update. A frozen teacher supplies a visual vector at each site. The auxiliary loss predicts a hidden site's centered direction from the remaining visible sites and their geometry. The target can come from the same receipt or a different one. A third condition has zero auxiliary weight. All conditions include supervision. The predictor is removed for delivery. See the [geometry and its limitations](mechanism.md).

| Reader | Correct field V / T | Correct when printed V / T | Correct and located V / T | All five V / T |
| --- | ---: | ---: | ---: | ---: |
| No prediction | 467 / 448 | 312 / 290 | 312 / 289 | 80 / 68 |
| Different receipt | 461 / 450 | 310 / 292 | 310 / 290 | 75 / 68 |
| Same receipt | 464 / 449 | 311 / 291 | 311 / 289 | 77 / 67 |
| Earlier Outside | 465 / 450 | 313 / 290 | 311 / 290 | 78 / 70 |
| Earlier Independent | 461 / 447 | 309 / 286 | 308 / 283 | 75 / 67 |
| 8B record | 407 / 404 | 302 / 296 | — | 34 / 42 |
| 8B separate | 415 / 420 | 295 / 286 | — | 32 / 44 |

V and T denote validation and test. Each has 500 fields and 100 photographs, with 340 and 326 printed fields respectively. On test the same-receipt auxiliary objective gained four grounded amounts and lost four against no prediction. Against the different receipt it gained two and lost three. No positive lower limit held. A single training seed cannot establish general effects of representation prediction.

## Time, scope and decision

On the test photographs the same-receipt reader took 3.975 s including 2.709 s of image decoding. The 8B record and separate-question totals were 37.51 and 39.50 times as long. With RGB pixels ready, the ratios were 114.75 and 120.91. The [separate time measurements](result.json) include warm computation and packet assembly. They exclude process startup, model restoration, network transfer and display. This comparison concerns five receipt fields on one RTX 4090 D. It is no estimate for unrestricted questions or conversation.

The all-field differences against the two earlier small readers missed the strict −2 percentage point lower limit on test. The printed-only comparison missed that limit against the 8B record on both splits. The original reader stays in service. The auxiliary fit also declined 13 test fields with a proposal near the right place, and misplaced punctuation on 10 correctly located numeric strings.

[Target preparation](target.json) · [No prediction](plain.json) · [Different receipt](other.json) · [Same receipt](matched.json) · [Return](write.json) · [Verification](seal.json) · [Paired intervals](result.json) · [Independent arithmetic](check.json)

The first attempt to tabulate the frozen packets used a format without coordinates for the earlier Outside reader. An assertion stopped the comparison before saving a score table. The corrected scorer applies the same region format to all four region-bearing replays and checks every previous aggregate other than time against the original, including proposal counts. No weights, packet, criterion or answer changed.
