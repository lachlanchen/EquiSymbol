# Was it the right calculation?

The bilingual reader answered 0 of 59 pictured Chinese exercises exactly. After training on equations it gave **42 correct numbers**. For 41, the operation and both values it showed agreed with the equation. A fit given credit for the final number alone gave **40** and **39** respectively. This sample fell five patterns short of the planned minimum.

[Design](protocol.md) · [Loss and display guarantee](law.md) · [Training](../../../research/reading_quantities/) · [External questions](../variable-questions/) · [Earlier reader](../retained-answers/)

## Supervision from a written equation

A page may contain a numeral that happens to be the answer to a different calculation. For the **Result** fit we accepted any numerical route giving the correct answer. For **Calculation** the operation and both operand values had to match the published equation. We summed over repeated mentions. The network received only a question and the passage, both as marks. At inference each model had the same choices, including quoting the page and declining to answer.

The [original training split](https://github.com/Chenny0808/ape210k/tree/52c52ebb517fdcd3dc69e908cc45f8bb0a121094/data) of [Ape210K](https://arxiv.org/abs/2009.11506) contained 200,488 records. We retained 2,510 exercises with a sum or nonnegative difference, an exact decimal answer and two operand positions in the passage. Of these, 66 had several compatible position pairs. Another operation or pair could give the same result in 600.

We started each fit from the same 26,678,215-parameter reader. Its camera and fixed supporting assets are additional. All parameters of the neural reader could change. Each fit made 13,713 updates on one RTX 4090 D with the same sequence of optical batches. We replayed 162,549 article questions and 68,897 DROP questions once and presented every admitted Chinese exercise eight times. The training loops took 473.3 s for [Result](result_only.json) and 452.4 s for [Calculation](calculation.json). The [check](check.json) compares the initial tensors and batch addresses.

The [reload check](restore.md) first rejected log probabilities of zero-mass quotations that extend past the printed page. The stored terminal tensors and batches were preserved. GPU measurements for Result cover only the restore.

## Validation

From 5,000 validation questions, 59 distinct patterns survived the grammar and overlap screen. This is below the planned minimum of 64. Use these results to diagnose the readers. They do not qualify a new option. See [the full accounting](course.json) for excluded questions.

| Exercise | Cases | First two | Original | Result | Calculation | Values read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ape pictures | 59 | 34 | 0/0 | 40/39 | 42/41 | 59 |
| Ape typed | 59 | 34 | 0/0 | 39/38 | 41/40 | 59 |
| Ape other page | 59 | 0 | 0/0 | 1/0 | 1/0 | 0 |
| Ape sums | 19 | 1 | 0/0 | 12/12 | 14/14 | 19 |
| Ape differences | 40 | 33 | 0/0 | 28/27 | 28/27 | 40 |

Each model cell shows exact number / exact with matching operation and operand values. First two applies the training majority operation to the first two observed quantities. Values read counts lists matching the original values in order. Sums and differences use intact pictures. The comparison in points uses 10,000 paired resamples of the patterns.

| Comparison | Correct number (95% interval) | Supported (95% interval) |
| --- | ---: | ---: |
| Calculation − Exchanged | 69.49 [57.63, 81.36] | 69.49 [57.63, 81.36] |
| Calculation − Result | 3.39 [-5.08, 11.86] | 3.39 [-5.08, 11.86] |
| Calculation − Original | 71.19 [59.32, 83.05] | 69.49 [57.63, 81.36] |
| Result − Exchanged | 66.10 [54.24, 77.97] | 66.10 [54.24, 77.97] |
| Result − Original | 67.80 [55.93, 79.66] | 66.10 [54.24, 77.97] |
| Original − Exchanged | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

All 59 photographed lists of numbers matched the originals. The Calculation reader chose 27 sums and 30 differences. It also quoted once and declined once. Four questions moved from wrong to right against Result and two moved from right to wrong. The interval includes zero. Either objective taught the model to use the printed page. This comparison cannot establish a benefit specific to equations. The page contained more than two quantities in 12 cases. Calculation got 7 of those right. Of 16 cases where another route gave the target value, it got 10 right and supported 9 by the annotated operation and quantities.

## Earlier photographed questions

| Source | Questions | Original | Result | Calculation | Changed packet | Changed credit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DROP | 383 | 256 | 254 | 256 | 0 | 0 |
| QuAC | 256 | 106 | 108 | 109 | 0 | 0 |
| CJRC | 248 | 191 | 192 | 192 | 0 | 0 |

All three current readers ran on one CPU. The two change columns compare the original reader in this run with its earlier GPU measurements. DROP uses its released scoring program. QuAC and CJRC include correctly declined questions.

Calculation kept the initial DROP count of 256. It answered or correctly declined three more English questions and one more Chinese question. These earlier cases check retention and include substantial error rates.

## The original transfer question

The [earlier demonstration](../retained-answers/#a-worked-example-in-two-languages) used our own published figures about a receipt reader. The question asks for the difference between 109 and 66. This is a known failure selected before training. It carries no independent evidence of generality.

[Read the page](../retained-answers/example/zh/page.png)

![Chinese question](../retained-answers/example/zh/q6.png)

**Original** ([reuse the reply](worked/8cb5487840394a3b0f60fad9a05f7858ac17afea63e126e49b3ca90b0f6229eb.eqg))

![Original Original output](worked/92690fcdf1a64df1b2656df5eda8b44994705f88a9ade387ace7591bfa136ca4.png)

**Result** ([reuse the reply](worked/59d09e44ce54d0aa3b3dfdda08b7fc412a32700516b40f2c3ca249587eb5b5f3.eqg))

![Original Result output](worked/4ed0b08f2a6235827c8b471847eced211be8fb12d2e4ed80caef345fc9bd0212.png)

**Calculation** ([reuse the reply](worked/59d09e44ce54d0aa3b3dfdda08b7fc412a32700516b40f2c3ca249587eb5b5f3.eqg))

![Original Calculation output](worked/4ed0b08f2a6235827c8b471847eced211be8fb12d2e4ed80caef345fc9bd0212.png)

| Language | Input | Original | Result | Calculation |
| --- | ---: | ---: | ---: | ---: |
| en | typed | 43 | 43 | 43 |
| en | eqg | 43 | 43 | 43 |
| en | pictured | 43 | 43 | 43 |
| zh | typed | 五字段阅读器读对了66张 | 43 | 43 |
| zh | eqg | 五字段阅读器读对了66张 | 43 | 43 |
| zh | pictured | 五字段阅读器读对了66张 | 43 | 43 |

Both fits now returned **43** in all three Chinese formats and retained all seven English decisions. In Chinese, each fit passed just two of the seven checks, the difference and one warranted refusal. The original had quoted 109张 and 66张. Although those contain the right quantities, the unit characters failed the strict number format. The trained replies to those same two questions, **38** and **81**, give wrong values. The exact score hides these losses.

The [public index](example.json) binds all 126 response records from this example, including the mistakes. Each nonempty response links to a PNG and a reusable EQG by digest in [worked](worked/). The [inference](read.json), [output seal](freeze.json), [scores](result.json) and [independent recount](check.json) retain the evidence addresses for the private validation cases.
