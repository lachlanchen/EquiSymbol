# Reading a page that may not contain the answer

When the question was a second image, the reader quoted the answer and correctly declined the other question on **66 of 124 Chinese passages**. It made both decisions correctly on only **22 of 128 English passages**. Each page required both a useful quotation and a correct refusal.

[Design](protocol.md) · [Six serving assets](reader.json) · [Panel](panel.json) · [Unscored outputs](freeze.json) · [Scores](result.json) · [Recount](check.json)

## Two questions about the same page

The [Joint reader](../reading-windows/) can choose an interval or an empty response. We paired its original weights with the [Region camera](../reading-reflow/). The application accepts a pictured passage and a typed question, or two separate pictures. It uses the scores from the reader itself and its original rule to decline. No second model supplies a missing answer. A quotation includes a reusable strip of marks and coordinates in the page. If the camera proposes a different spelling, the original marks remain available separately.

| Passages | Question | Exact positive | Correct decline | Both correct | Usable | Quotations | Declines | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QuAC | Typed | 41/128 | 71/128 | 22/128 | 255/256 | 164 | 92 | 1700.0 |
| QuAC | Printed | 41/128 | 71/128 | 22/128 | 255/256 | 164 | 92 | 1717.8 |
| QuAC | Printed, other page | 0/128 | 115/128 | 0/128 | 256/256 | 37 | 219 | 1691.4 |
| CJRC | Typed | 84/124 | 100/124 | 65/124 | 248/248 | 131 | 117 | 760.8 |
| CJRC | Printed | 80/124 | 105/124 | 66/124 | 248/248 | 115 | 133 | 764.3 |
| CJRC | Printed, other page | 0/124 | 123/124 | 0/124 | 248/248 | 3 | 245 | 769.3 |

A reader that always declines would receive full negative credit and no complete pages. Each page contributes a positive and a negative question. For a positive, a nonempty identifiable reading must match an accepted answer after removing whitespace. For a negative, only an explicit empty decision counts. The last two rows for each collection take the same question image. The displacement condition pairs it with the next eligible passage of the same language. It uses the original labels throughout. A question displaced in this way might have an answer on the other page. Times report the median for completed calls after loading. They include forming the export files.

| Collection | Printed minus typed (pp) | Printed minus displaced (pp) | CPU/GPU same action | Same location and reading or same refusal |
| --- | ---: | ---: | ---: | ---: |
| QuAC | 0.00 [0.00, 0.00] | 32.03 [24.22, 40.63] | 256/256 | 255/256 |
| CJRC | -3.23 [-8.06, 0.81] | 64.52 [55.65, 73.39] | 247/248 | 246/248 |

The first two columns measure the change in **positive exact answers** in percentage points with paired 95% percentile intervals. For each collection we resampled its original passage groups with replacement 10,000 times. Both questions and their three conditions stayed together. The last two columns compare typed questions to an earlier GPU run, covering both positive and negative cases.

The page determined many of the correct answers. On displacement no positive quotation matched the old key. Changing to a typeset question had a much smaller effect. On CJRC two positive answers became right and six became wrong. Five more negative decisions were correct. On QuAC the sets of correct positive answers agreed, yet the reader still offered a quotation for 57 of 128 unsupported questions.

## Application boundary

The Chinese collection passed the thresholds for an optional reading aid. The English collection failed on complete pages. We expose one trained bilingual reader, label the English use experimental, and keep the conversation reader available. A refusal means the network chose its empty action. A human reader still has to check for an answer.

The standalone loader restores 23,898,604 parameters, including 22,185,959 in Joint, and consumes 117,134,532 asset bytes. [Construction checks](construct.json) compare the tensors with the original training releases. On the first two passages in each language, 8 of 8 decisions and returned file records agreed with the [optical summary](../mark-sheet/). The application trial used the summary. The producer closed all 1,512 attempts before joining answers. 0 attempts returned input or processing failures. The results include those failures.

The [earlier comparison](../reading-reflow/) used these development passages. This test changes the interface and how the question reaches the camera. It gives no independent estimate on new articles. Chinese CJRC contains court documents, while QuAC contains English encyclopaedic passages. Differences between them cannot be attributed to script alone. Original material, replies and locations stay on the workstation.

A quotation must decode to a nonempty string after removing spaces to count as usable. One of the 256 English calls with both inputs in print missed this criterion, although the reader still produced a file.
