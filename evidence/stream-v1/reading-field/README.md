# Where should the reader look a second time?

[Selection and training](equation.md) · [Protocol](protocol.md) · [Scores](result.json) · [Independent recount](recount.json) · [Rounding](stability.md) · [Deployable reader](../shared-reader/)

On 2,801 questions about 500 infographics the 8B reader returned 1,953 exact answers with a learned second view and 2,008 on the whole page. The second view lowered the primary reading score. The paired change was −1.73 (−3.21 to −0.22) percentage points. Field remains an experimental view.

## The evidence the writer sees

The reader first sees a small version of the page. At each attention head we subtract the score recorded at the end of the image from the score after the question. A learned sum of these differences and their contrasts with the neighbourhood assigns weight to each site. The model reopens the highest-weight rectangle at its original coordinates. It then sees the overview and detail together and writes its own answer. It receives no transcription or candidates.

The [invariance argument](principle.md) borrows the cancellation of shared preferences from [statistical weights in binding](https://doi.org/10.1073/pnas.1015616108). [Retinal receptive fields](https://pubmed.ncbi.nlm.nih.gov/13035466/) motivate the local comparisons. Neither assumption implies a gain on documents. [Work on visual cropping](https://arxiv.org/abs/2502.17422) and [learning to locate evidence in documents](https://aclanthology.org/2026.findings-acl.16/) precede this experiment. The new test separates the change over the question, the local contrast and the assignment of crops within a page.

We fitted 896 coefficients at 2B and 2,304 at 8B on the same 4,096 [DocVQA](https://arxiv.org/abs/2007.00398) training examples with spatial supervision. The [visual language backbone](source.json) stayed frozen. After uses a single observation at the end of the request. Difference omits the neighbourhood. Centre receives a central rectangle. Overview has up to 384 positions. Whole uses 896. Each paired view has up to 384 plus 512 for writing. Selecting a region also requires a pass over the overview.

## Transfer to [InfographicVQA](https://site.docvqa.org/datasets/infographicvqa)

Backbone | View | ANLS (%) | Exact | Stopped | Field minus view in points (95% interval) | Field exact gains / losses
---|---|---:|---:|---:|---:|---:
2B | Overview | 51.25 | 1,219 | 2,794 | 5.84 (4.00 to 7.67) | 404 / 199
2B | Whole | 63.48 | 1,599 | 2,795 | −6.38 (−8.15 to −4.61) | 232 / 407
2B | Field | 57.09 | 1,424 | 2,789 | — | —
8B | Overview | 65.69 | 1,626 | 2,796 | 9.38 (7.68 to 11.14) | 441 / 114
8B | Whole | 76.80 | 2,008 | 2,799 | −1.73 (−3.21 to −0.22) | 227 / 282
8B | Centre | 65.81 | 1,635 | 2,795 | 9.26 (7.61 to 10.94) | 441 / 123
8B | After | 76.12 | 1,986 | 2,798 | −1.04 (−1.84 to −0.27) | 65 / 98
8B | Difference | 75.10 | 1,953 | 2,797 | −0.03 (−0.86 to 0.81) | 70 / 70
8B | Field | 75.08 | 1,953 | 2,800 | — | —

All questions from the validation edition remain in the denominator. Lowercase and join whitespace before comparing with each reference. The score uses the best normalised edit similarity if it exceeds one half, and zero otherwise. Empty, undecodable and unfinished answers receive zero. Exact matches use the same normalisation. A stop alone earns no credit. The [full results](result.json) include literal matches and differences between backbones. We resampled whole images 10,000 times, retaining the questions on each and weighting questions equally.

Against After, Field lost 1.04 points. Against Difference the interval spanned zero. Neither comparison supports a benefit from the added mechanism. A positive score against a small preview alone cannot establish an improvement over the whole page. The [rounding calculation](stability.json) certified the crop against the specified score perturbations for 1,256 smaller and 949 larger reader questions. These certificates concern the coordinates, even when the answer is wrong.

[Changing the area and measuring time](../optimal-view/) · [Trading regions on the same page](../matched-gaze/)
