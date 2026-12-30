# A page on the right topic can still lack the answer

The visual reader took 1,240 new pictures of questions and their associated pages and returned answers on all of them. Its proposed check rejected 191 of 192 questions paired with an unrelated passage. When the question was about the right passage but could not be answered there, it accepted **65 of 140**. We left the application unchanged.

## What counts as evidence

We kept the [32,165,390-parameter reader](../screen-energy/) fixed. A supported answer must match an accepted spelling and identify the right area on the source, using the same reference for both judgments. The overlap must cover at least 80% of its nonspace marks and 80% of the returned marks. Only a quotation can qualify. Review earns zero, accepting a supported quotation earns one, and a false acceptance costs three. Consequently the cutoff for a calibrated probability is 0.75. These are study costs. The probabilities can be wrong.

We used 830 quotable replies among 960 earlier calls to fit two small logistic models. In 518 the answer and location matched. Strength uses the reader's confidence and three lengths. Link adds the number and rarity of shared sequences in the two glyph streams. The [calculation and proof](overlap.md) concern matches under a random rearrangement of marks. A rare shared phrase can just be the topic of a question.

## New paragraphs

We selected the next 96 Wikipedia paragraphs and 96 Reddit comments from [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html). Each had two questions, each presented in two layouts. We also displaced the page for the first question in the phone layout. [Selection](source.json) preceded all 1,240 calls. The interval resamples paragraphs within each source, keeping repeated questions, layouts and their displaced presentations together.

| Decision on the 960 calls | Accept | Supported | False | Net per call |
| --- | ---: | ---: | ---: | ---: |
| Accept every quotation | 816 | 498 | 318 | −0.4750 |
| Review all | 0 | 0 | 0 | 0 |
| Peak probability | 326 | 260 | 66 | 0.0646 |
| Strength | 297 | 243 | 54 | 0.0844 |
| Link | 326 | 266 | 60 | 0.0896 |
| Link with page order reversed in the check | 94 | 87 | 7 | 0.0688 |

Link accepted 325 of 768 intact replies and one of 192 displaced replies. Of the 326 it accepted, 81.6% met both criteria. Net value exceeded review of every call by 0.090 (95% interval 0.004 to 0.174). The change against Peak was 0.025 (−0.027 to 0.078), against Strength 0.005 (−0.028 to 0.039) and against reversed page features 0.021 (−0.054 to 0.094). In particular, these data cannot establish an advantage for the direction of the shared runs. Forcing equal numbers of acceptances gave a net value of 0.0896 for Link and 0.0896 for Strength.

## Questions with no answer in the passage

A separate check used 140 development paragraphs from [SQuAD 2.0](https://aclanthology.org/P18-2124/), each with one question of each kind. These materials have been used in this project. The balanced mix is a stress test. Link accepted 86 answers on the positive side, of which 74 were supported. It also accepted 65 on the unanswerable side. Its mean net value over the 280 requests was −0.561, compared with −0.479 for Strength and −0.336 for Peak. The [release conditions](protocol.md) failed on uncertainty and transfer. A page exchange alone gives an incomplete measure of risk.

## Reproduction

* [Layout and capture](render.json), [fit and coefficients](fit.json), [all inference costs](read.json), [image and replay checks](seal.json), [scores](result.json), [independent verification](check.json), [implementation](../../../research/linked_support/).
* The [first archive](recovery.md) contained a tuple versus list comparison error. The repeat preserved every original page, question, quotation, location and decision. Floating probabilities differed on 675 calls and one or more estimated scores on 581. The independent check first received a list containing one digest where its interface required a string. Passing the digest itself verified all 1,240 replies and ten intervals, with maximum absolute difference below 5 × 10⁻¹⁶.
* One RTX 4090 D and one CPU thread. The 960 main requests took 49.94 s summed across calls. Full measurement of glyph features, including readback, took 15.01 s across all 1,240 records. Model setup took 3.48 s separately. These are measured intervals with different boundaries. Raw pages, questions and answer pictures stay local.
