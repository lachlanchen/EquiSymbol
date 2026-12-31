# Can the last line affect how a reader sees the first?

The 19.29-million-parameter Page reader answered 2,303 of 5,349 scan questions exactly. The earlier shared reader got 2,077. With the new architecture, allowing distant regions to exchange information gave only 46 additional hits over an otherwise matched training run. The interval includes zero.

[Study design](protocol.md) · [Memory and mass](memory.md) · [Training records](training.json) · [Both systems](release.json) · [Frozen replies](freeze.json) · [Scores](result.json)

## Learning across a page

The camera reads uncut pictures. A long scan yields overlapping views, each of up to 960 marks including the question. For each question a reader chooses one interval of up to 96 positions. The copies of a mark split its base weight. The same question appears in every view but adds no mark to this memory.

We started both readers from the same four visual blocks and used the same scan training examples, order and parameter budget. At each of two depths the model writes 32 averages of visual runs. A run can draw from any of those averages when it updates its own representation. **Local** uses only the runs in its view. **Page** pools the runs from every view of the same request. The two versions learned independently with this one difference.

| Questions | Count | Page | Local | Aligned | Spatial | Page minus Local [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 5349 | 55.45 | 54.94 | 51.13 | 48.69 | 0.51 [-0.46, 1.47] |
| Disjoint | 1897 | 57.35 | 56.55 | 54.19 | 49.62 | 0.80 [-0.85, 2.40] |
| One view | 2193 | 53.32 | 51.77 | 48.49 | 45.83 | 1.55 [0.09, 3.02] |
| Several views | 3156 | 56.93 | 57.15 | 52.97 | 50.68 | -0.22 [-1.49, 1.05] |

Scores above give normalized edit similarity (ANLS) out of 100. The disjoint set excludes source documents or images overlapping the training scans. The view analysis counts questions using Page's route. Aligned is the [earlier shared reader](../one-field/). Spatial is a [specialist for scans](../document-reading/). The initial reader has no scan adaptation. The erasure and exchange controls use Page.

| Comparison | Exact on full set | Page minus comparator, ANLS points | Exact difference, points |
| --- | ---: | ---: | ---: |
| Page | 2303 | — | — |
| Local | 2257 | 0.51 [-0.46, 1.47] | 0.86 [-0.08, 1.78] |
| Aligned | 2077 | 4.32 [3.09, 5.57] | 4.23 [3.05, 5.42] |
| Spatial | 2006 | 6.76 [5.42, 8.13] | 5.55 [4.32, 6.79] |
| Initial | 635 | 37.79 [35.69, 39.85] | 31.18 [29.14, 33.20] |
| Erased question | 130 | 51.54 [49.56, 53.58] | 40.62 [38.68, 42.65] |
| Other scan | 22 | 54.51 [52.53, 56.55] | 42.64 [40.65, 44.70] |

The intervals use 10,000 paired draws of source documents. Two separately trained models can differ even on short inputs. The [within-model experiment](../field-communication/) switches the memory while holding the weights fixed.

The advantage on one-view inputs is revealing. Within one view the two averaging rules coincide for matching weights. The different training histories can still produce different answers. On 3,156 questions with several views, where communication can affect the computation directly, Page averaged 0.22 points below Local.

Both readers trained for 54,194 updates on 37,120 questions, with 440,472 view presentations apiece. On one RTX 4090 D the Page training job took 808.9 seconds and Local took 780.0 seconds. Peak allocation for each was 3.89 GiB. The automatic camera selected the scan route on 1,279 of 1,285 distinct page images. It directed 18 questions to the line camera.

## A second kind of input

| Paragraph printing | Pages sent to the line camera | Questions | Located | Spelled | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sans serif | 381 / 385 | 770 | 425 | 395 | 395 |
| Serif | 379 / 385 | 770 | 418 | 416 | 416 |

The location test uses printed ink and the spelling test uses the reader's projection. The language body, both cameras, the selector and the writer contain 19,291,863 learned parameters together. Qwen3-VL-2B-Instruct has 2,127,532,032. That is a ratio of 110.28.

| Registered condition | Met |
| --- | ---: |
| Positive ANLS lower limit against Local over all questions | No |
| Better than Aligned, sensitive to question and page, within the fixed margin of Spatial | Yes |
| At least 99% of scans sent to the intended camera | Yes |
| At least half of all scan answers exact | No |
| Retained paragraph spelling, location and camera threshold | No |
| All transfer requirements including size | No |
| All conditions for comparable quality | No |
| Hundredfold parameter reduction at comparable quality | No |
| Hundredfold speed at comparable quality | No |

The automatic choice of camera missed the 99% criterion on both paragraph printings. With sans serif the cutoff required one more correct routing decision. Relative to the same reader with the line camera supplied, automatic choice lost no hits on sans serif and one on serif, for both location and spelling. Requiring both answers on a page to be correctly located gave the same counts for both routing policies. Erasing the question left 67 and 73 located answers. The selector remains a practical source of failure even when the weights for the two kinds of page fit together.

On the [fixed comparison](../document-reading/) of 256 scans, the native system gave 106 exact answers and Qwen3-VL-2B-Instruct gave 187. The exact difference was −31.64 percentage points, with a paired interval from −39.06 to −24.22. Median time for all 256 requests was 19.80 seconds versus 184.12, a factor of 9.30 on the same board. The ratio of individual median latencies was 10.76. These measurements include the cost of reading the images. The application keeps its earlier readers and the documented choices of input. The component comparison uses a reused validation set, with one training run per condition. The intervals represent differences among documents and leave training variation unmeasured.

These scans and paragraphs have already been measured with other readers. The frozen controls distinguish reliance on the supplied content from getting an answer without seeing the page. They cannot establish general conversation or familiarity with another script. Original images, fitted weights and answer records remain private.
