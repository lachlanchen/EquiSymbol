# Reading across typefaces by borrowing ink

When an English question and its passage were printed in two different faces, the [reader](../) found 3 of 374 accepted answers at the correct locations. Linking matching shapes across the two faces raised this to 30. Showing the reader the **same averaged picture** at both ends of each link raised it to 57. Showing it the **question picture** instead gave 67 in a secondary comparison. These interventions use the shapes in the current question and passage. The returned pixels always come from the untouched passage.

The [registered comparison](plan.md) failed. Chinese selections showed little advantage over links alone. The safety margin on English same-print questions was missed even though the net change was zero. The deployed reader remains unchanged.

## Exact selections

The first rows use previously studied MLQA questions with a newly changed passage print, with their same-print controls. The partial form change also exchanges some simplified and traditional Chinese shapes. The last two rows are the earlier DRCD development questions. No DRCD test question enters this study.

| Collection and print | n | Raw | Links | Question | Passage | Centre | Rotated |
|---|---:|---:|---:|---:|---:|---:|---:|
| English, original |374|118|118|116|117|118|117|
| English, different |374|3|30|67|30|57|8|
| English, correct in both |374|2|24|53|23|47|6|
| Chinese, original |529|36|42|45|43|45|42|
| Chinese, different |529|10|21|21|19|23|21|
| Chinese, correct in both |529|6|11|11|9|11|10|
| Chinese, different and partial form change |529|11|13|18|16|17|16|
| DRCD, original |606|258|263|260|262|263|262|
| DRCD, different |606|52|112|114|107|114|55|

On the 374 English changes, Centre gained 37 answers and lost ten relative to Links. Its difference was +7.2 percentage points with a paired 95% article interval of +3.7 to +10.7. The Chinese interval against Links was −0.6 to +1.3 points, and against rotated partners it was −0.6 to +1.5. The English original-print interval against Raw was −1.1 to +1.1 points. Its lower limit needed to exceed −1. With the earlier reserve included, Centre reached 65/498 and 28/705 on changed prints. [All 33 comparisons](result.json) retain the reserve and article exposure splits separately.

Borrowing the question picture is asymmetric. Its English result and the poorer reverse transfer suggest that the reader depends on which face is preserved. The [midpoint argument](../../../../../../research/formal/PairedInk.lean) concerns distortion in image space. It offers no guarantee about an answer after nonlinear processing.

## Cost and verification

The [two-print layer](../../../../../../radial/paired_ink.py) uses 20,608 matcher parameters alongside 381,666 reading parameters. The packed reader takes 1,562,688 bytes and the matcher 82,728. On 32 pages per language, four alternating timed rounds after warmup gave median times of 3.36 ms for Raw and 3.77 ms for Centre on one CPU core, including thumbnail construction and the returned image. The mean time increased 11.8%. Small latency changes and limited transfer make this an optional research mode.

The [inputs](sources.json) and [frozen outputs](freeze.json) cover 4,323 views and 744,693,036 scores. An [address and pixel audit](audit.json) recovered all 25,938 outputs, including 2,891 prior comparisons with identical addresses and pixels. A [separate recount](recount.json) verified the 198 intervals and [640 timing records](clock.json) including warmup. All measurements used one host core with a 5 GiB ceiling and no swap. The competition is between exact extractive selections. It does not measure unrestricted writing.
