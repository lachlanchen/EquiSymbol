# Can one set of language weights also read the drawing?

Sharing the conversational [assistant](../../assistant/) recovered **593 of 636** modern characters in passages containing a historical image. The [earlier language model](../) read 605. The assistant gained one answer and lost 13. Its difference was −1.89 percentage points (95% character-cluster interval −3.15 to −0.79). The lower limit missed the [two-point tolerance](plan.md), so the earlier checkpoint remains the calibrated standalone reader.

| Evidence presented to the assistant | Correct | Difference favouring both sides and the image in percentage points (95% interval) |
| --- | ---: | ---: |
| Best character from the left context alone | 281 | 49.1 (43.5 to 54.5) |
| Historical image alone | 477 | 18.2 (15.0 to 21.7) |
| Left context and image | 579 | 2.2 (0.9 to 3.5) |
| Exchanged context | 388 | 32.2 (28.2 to 36.4) |
| Exchanged image | 115 | 75.2 (71.0 to 79.2) |
| Both sides and the image | 593 | — |

Development chose 0.75 for the log probability of the proposed spelling after its prefix and 0.5 for that of the visible suffix after the proposal, with unit weight for visual evidence. Of 43 errors, 32 came from the limited proposal list. The eight visual guesses included 556 answers. Four further language proposals brought coverage to 604, down from 611. Eleven remaining errors occurred during ranking. By collection, the combined rule read 407/437 EVOBC, 148/161 Hanziyuan and 38/38 OBIMD. All 356 target characters belong to the optical alphabet. These are the same pictured substitutions into modern text as in the earlier evaluation, with boundaries supplied.

The [development search](fit.json) and [sealed test run](freeze.json) took 1,121 s and 1,216 s on one CPU core. Median scoring time on test was 660 ms per view. The largest numerical difference against a full forward pass on the checked test proposals was 0.000032 nats. Both views use the same 79,524,480 language parameters for reading and conversation. The comparison adds two scalar coefficients. Raw images and passages stay private.

[Shared reader](../../../../research/fit_stream_shared_context.py) · [Paired scoring](../../../../research/grade_stream_shared_context.py) · [Counts and contrasts](result.json)
