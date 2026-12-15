# Fitting a question in the visual feature space

Adding a small regression to a visual reader gave **246 correct Chinese XQuAD locations**, up from 217 for the compact predecessor and 232 for a 40.57-million-weight reader. A simpler control, trained with one scalar in place of the matrix inverse, gave 249. Across languages neither accuracy condition passed. The deployed reader remains unchanged.

## Does the matrix matter?

For each of sixteen response coordinates, fit a regularized linear map to the visible question. The increase in its minimized loss if one adds a passage mark is the squared residual divided by one plus leverage. The model learns how to use this extra measurement to choose the two ends of its answer. It has access to neither a transcription of the question nor a list of candidate answers. See the [identity](derivation.md), [training design](design.md), [evaluation design](evaluation.md) and [fitted model files](../../../../../models/glyph-stream/admission/).

*Ridge* fits the whole covariance. *Scalar* divides by the isotropic estimate throughout training and reading. *Substitute* changes only the readout calculation after training Ridge. *More* is the [earlier compact reader](../parallel/). *Large* uses 40,566,178 weights. *Erased* uses Ridge with question ink and agreement channels removed, preserving length. The table counts exact locations in original glyphs.

| Questions | N | Ridge | Scalar | Substitute | More | Large | Erased |
|---|---:|---:|---:|---:|---:|---:|---:|
| XQuAD English | 1,190 | 435 | 431 | 47 | 432 | 629 | 30 |
| XQuAD Chinese | 1,190 | 246 | 249 | 80 | 217 | 232 | 13 |
| MLQA English | 374 | 118 | 112 | 20 | 118 | 196 | 22 |
| MLQA Chinese | 529 | 39 | 42 | 17 | 36 | 49 | 5 |

Ridge changed 82 English outcomes relative to Scalar, gaining 43 and losing 39. On Chinese it gained 42 and lost 45. **Replacing an operation after fitting is a poor test of its necessity during training.** The sharp loss on Substitute shows sensitivity to this intervention. The fitted Scalar control tests whether retraining can recover the performance.

XQuAD has 48 articles per language. We computed a rate for each article and drew 10,000 paired bootstrap samples with replacement. These are 95% intervals for Ridge minus each comparison in percentage points.

| Comparison | English | Chinese |
|---|---:|---:|
| Scalar | −0.89 to +2.14 | −1.86 to +1.17 |
| More | −0.74 to +2.18 | +0.91 to +3.82 |
| Large | −19.13 to −13.00 | −1.66 to +3.88 |
| Erased | +30.74 to +37.20 | +17.04 to +22.78 |

The signal relative to More in Chinese did not establish a matrix advantage. The lower limit against Large fell below the −3 point retention threshold in English. On the two prior MLQA collections the Ridge minus Scalar intervals were −0.80 to +4.01 and −2.27 to +1.13 points. Both benchmarks have been used before. The 342 long XQuAD items used overlapping windows with shared score alignment, and 13 English answers exceeded the reader's 96-cell width. Every item entered the denominator. The five intact methods had matching totals for exact location and exact picture on these questions. A span selection test provides no measure of free answer writing.

## Costs

Each new reader uses 400,866 learned weights, including 19,200 added to More. Starting at the same shifted checkpoint, each ran 14,830 more steps on one RTX 4090 D. The complete Ridge and Scalar jobs measured 276.72 and 279.26 seconds respectively. Peak allocated GPU memory was below 1.95 GiB. The corresponding changes in the board energy counter were 35.84 and 35.73 kJ. Neither timing includes the shared earlier training.

On the same 64 prepared requests, each entry gives the median of five complete warm sweeps divided by 64, measured from input glyphs through the returned cells. Each backend ran on one CPU core with or without GPU assistance.

| Mode | CPU, ms | RTX 4090 D, ms |
|---|---:|---:|
| Ridge | 8.224 | 5.695 |
| Scalar | 7.899 | 5.528 |
| Substitute | 7.712 | 5.384 |
| More | 6.943 | 4.748 |
| Large | 526.976 | 16.814 |

Ridge used 101.2 times fewer learned weights than Large. Measured speed ratios were 64.08 on the CPU and 2.95 on the GPU. These are implementation measurements at batch one. They exclude image segmentation, initialization and language generation, and the models differ sharply on English.

## Evidence

[Initialization](jobs.json) · [Ridge](ridge.json) · [Scalar](scalar.json) · [Joint predictions](freeze.json) · [Location and pixel replay](audit.json) · [Scores](result.json) · [CPU measurements](cpu/result.json) · [GPU measurements](cuda/result.json) · [Independent recount](verification.json)

The numerical audit checked 32,830 answers and 1,555,550,610 legal scores, including both views of the long inputs. The [recount](../../../../../research/recount_stream_question_innovation.py) verified all 20 interval estimates to within $3\times10^{-16}$, 3,840 timing entries and eight end-to-end reader calls. Individual requests, timing rows, scores and texts remain private.
