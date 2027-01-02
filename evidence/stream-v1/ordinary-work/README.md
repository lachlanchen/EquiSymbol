# A person asking one question at a time

[Use the reader](../../../docs/linked-pages.md) · [Plan](protocol.md) · [Jobs](emit.json) · [Scores](score.json) · [Previous comparison](../calculation-paths/)

The installed writer returned the correct number on 182 of 250 pictured problems after one solution and on 188 after comparing nine. The second option corrected nine problems and lost three. Both paired intervals touched zero. For daily use the comparison remains optional.

## Reading the output of the installed command

We selected 250 distinct images by their hash from the 1,319 previously evaluated GSM8K test problems. Each file was given to the installed command twice in a list of 500 requests. Half began with the plain calculation and half with the nine solutions. The command ran in a separate directory and saw only a request for a calculation and an image. Each call used the default setting for a new problem in the desktop interface. The writer stayed resident after the first request.

Ordinary runs greedy decoding on its own. First runs greedy decoding beside eight sampled solutions. Vote selects the first complete solution with the most common numerical result, breaking ties by first occurrence and keeping the first path on total failure. We rechecked this choice and the earliest decisive prefix from the decimal literals in the application record. We used the same default sample index on every problem, as a reader would. The earlier study used the problem index and larger batches.

| Output | Stopped, with text | Parsed | Consistent | Correct | Both | Previous correct | Previous both | Unchanged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 247 | 246 | 235 | 182 | 181 | 178 | 177 | 230 |
| First | 248 | 247 | 234 | 180 | 179 | 178 | 177 | 229 |
| Vote | 250 | 249 | 239 | 188 | 187 | 190 | 187 | 200 |

Correct requires a completed response with the right number after the separator. Both also requires every equality and the agreement of the last result with the stated number. Unchanged requires the identical paired glyph file (including its absence) and stop compared with the corresponding earlier response. All counts include all 250 problems.

## Within-problem changes

| Vote compared with | Measure | Gains | Losses | Change, points | 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary | Correct | 9 | 3 | 2.40 | 0.00 to 5.20 |
| Ordinary | Both | 9 | 3 | 2.40 | 0.00 to 5.20 |
| First | Correct | 9 | 1 | 3.20 | 0.80 to 5.60 |
| First | Both | 9 | 1 | 3.20 | 0.80 to 5.60 |

We resampled 250 questions with replacement 10,000 times, retaining all answers to a question together. The percentile intervals estimate uncertainty over these questions for this fitted writer and its fixed random streams. These are repeated public questions. We cannot exclude exposure during pretraining.

The ordinary calculation got the number and all checks right 181 times. Comparing solutions raised this to 187. The difference has a 95% interval of 0.0 to 5.2 percentage points for both scores. The larger study used different inference batches and sampling inputs. Its average benefit was larger. The 250-problem run is the one that tested this desktop action.

The [first verifier stopped](reopen.md) when recompressing the first pictured input changed its file length. All 1,000 files matched their recorded hashes and reproduced their original and interpreted pixel arrays, headers and code words. On re-encoding, 500 of 500 answer files were byte-identical. All 500 input files differed only in how they compressed the recorded pixels. The test retained the original files for comparison.

## What a request costs

With the first call excluded, median times were 1.13 s for a single reply and 1.67 s for the nine paths and selection. The 90th percentiles were 1.78 and 2.62 s. Before the [startup revision](../first-pass/), the first call took 42.52 s to open the writer. The full list took 792.61 s including start, image decoding, answer writing and exit. These times describe the installed command on one RTX 4090 D with its models already downloaded. They exclude the independent grading pass.

The replay checked 1,000 paired files (535 distinct). The two calls to a problem read the same page on 250/250 problems. On 250/250 the input glyph file also matched the earlier study. The ordinary and first solutions agreed in output and stop 233 times. Ordinary and vote agreed 215 times.

[Job selection and execution](../../../research/ordinary_work/emit.py) · [Independent checks](../../../research/ordinary_work/readback.py)
