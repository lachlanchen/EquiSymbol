# Matching a different hand with no character label

The compact writer learned to use two drawings of the same modern character to return a **third, unrelated drawing** selected from a table in the request. Replacing its stroke reader raised complete responses from **1,178 to 1,987 of 2,270**. That is a gain of 35.6 percentage points (95% paired interval 31.9 to 39.4). There were 850 gains and 41 losses. The 227 queried character identities were held out of practice. The original response and the correct image both came from the prompt. This tests visual correspondence and faithful recovery of original pixels. It does not establish transcription or knowledge of what the character means.

## A test of visual transfer

Each request gives eight pairs of drawings, followed by a new recording of one of the left-hand drawings. The model must return its partner and stop. Values vary independently of the query's meaning. A response receives credit only for the exact target raster stream, including alpha, with a model-generated end. The two writers always stopped. English requests improved from 586 to 989 and Chinese from 592 to 998, out of 1,135 each. We sampled ten requests per identity from 857 original recordings. The [source inventory](README.md) describes exclusions and the limits of writer independence.

The simpler cosine comparison is given the eight key positions. It chooses the closest key under four views of the normalized ink. It does not generate a reply.

| Optical training | Development out of 2,000 | Test out of 2,270 | Difference from previous row, percentage points (95% interval) |
| --- | ---: | ---: | ---: |
| Original stroke reader | — | 1,274 | — |
| More practice with the original alphabet collection | 1,171 | 1,333 | +2.6 (0.9 to 4.3) |
| Include NCCU cursive hands | 1,804 | 2,070 | +32.5 (28.8 to 36.3) |
| Also match Qwen visual similarities | 1,799 | 2,067 | −0.1 (−0.7 to 0.4) |

The development rule selected the cursive reader. On test it gained 823 and lost 27 relative to the original cosine reader. The learned writer still missed 112 of the matches obtained with key positions and recovered 29 others. The visual teacher changed 19 outcomes relative to cursive training alone, with eight gains and eleven losses. The data provide no evidence for a gain from that extra training loss. Qwen supplied only relationships among training images. It had no role in producing or scoring the answers.

## Cost and transfer to earlier tasks

Each continuation used 12,288 updates with 128 pairs per update. Each fitted reader has 264,864 parameters. We discarded the 634,240 temporary class coefficients. The three runs took 134, 124 and 150 seconds in order on one RTX 4090 D. The shared training process used 909 MB peak allocated device memory. [Teacher extraction](teacher.json) was separate. The [frozen assistant](../assistant/) and [visual writer](../interleaved/) were unchanged.

On the repeated Japanese handwriting panel the writer rose from 385 to 461 of 980 (+7.8 points, 5.0 to 10.4). Two ordered historical drawings remained correct on 256/256 requests. One exchanged historical example regressed. In the modified reading questions, a whole-word replacement fell from 642 to 634/800 (−1.0 point, −2.49 to +0.63), whereas a within-word replacement rose from 326 to 330/800. The first interval crossed the two-point regression limit. The original writer therefore remains the default under the [prespecified decision](metric.md).

[Training data](inputs.json) · [Schedule](training.json) · [Trials](panel.json) · [Fits](fit.json) · [Closed outputs](freeze.json) · [Paired results](result.json) · [Grader](../../../research/grade_stream_practice.py)
