# What does a correct answer cost on printed English questions?

A 32.17-million-parameter visual reader returned **134.3 times as many exact answers per GPU board joule** as Qwen3-VL-8B-Instruct on a fixed set of printed English questions. The 95% interval was 106.2 to 171.1. The energy cost per request differed by a factor of 66.1. The two ratios differ because the small reader answered more questions correctly. The smaller reader used the [line camera](../line-replay/) and its own trained weights. It ran independently of the larger model.

[Design](protocol.md) · [System and load](measure.json) · [Readings, block costs and recount](result.json) · [Question selection and earlier answers](../screen-energy/) · [Working command with visible evidence](../viewer/)

## One card, two passes

We repeated all 768 requests from the earlier [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html) comparison twice. They come from 192 English passages, two questions per passage and two printed layouts per question. Both readers took a picture of the question and a picture of the passage. The large model received the same instruction and 96-token limit as before. It generated an answer while the smaller model could select marks from a passage or a learned short answer. All scored reply fields reproduced the earlier release. This is a new measurement of operating costs with **known answers and known accuracy**.

| Reader | Measured requests | Stopped exact | Word F1 | Wall s | GPU board J | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lines | 1,536 | 1,086 | 81.71 | 25.966 | 3,109.8 | 15.63 |
| Qwen3-VL-8B | 1,536 | 534 | 65.42 | 737.622 | 205,411.1 | 390.52 |

The scorers reapplied the original alternatives to every reading. An unavailable reply from Lines and five capped replies from the larger model counted as failures on each pass. Both passes had the same 543 and 267 exact matches. We paid the cost of every attempt, including wrong answers. Thus Lines used 2.02 board J per incoming request and 2.86 board J per exact answer. The corresponding figures for 8B were 133.73 and 384.66 J.

| Lines rate divided by 8B rate | First pass | Second pass | Both | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Requests per second | 27.7 | 29.2 | 28.4 | 26.3–30.7 |
| Requests per board joule | 65.4 | 66.7 | 66.1 | 61.2–71.1 |
| Exact replies per second | 56.3 | 59.3 | 57.8 | 45.6–73.4 |
| Exact replies per board joule | 133.0 | 135.7 | 134.3 | 106.2–171.1 |

Only the final row cleared the registered 100-fold criterion. The rate in that row is (205,411.1 / 3,109.8) × (1,086 / 534). It depends on the accepted answer set, prompt and stopping convention. The 12 consecutive source blocks each contain 16 passages. We resampled the blocks together with both readers and both passes 10,000 times, taking 2.5 and 97.5 percentiles. This gives 12 sampling units. Neither pass adds new documents.

## Where the ratio changes

| Subset across both passes | Exact Lines / 8B | Requests per second | Requests per joule | Correct per joule |
| --- | ---: | ---: | ---: | ---: |
| Wikipedia | 556 / 212 | 31.5 | 72.9 | 191.1 |
| Reddit | 530 / 322 | 25.0 | 58.5 | 96.3 |
| First in block | 543 / 267 | 28.2 | 67.9 | 138.1 |
| Second in block | 543 / 267 | 28.6 | 64.3 | 130.7 |

The last three columns are rate ratios. The Reddit subset alone falls below 100. The wider display yielded 544 vs 282 exact matches across two passes and the narrow display 542 vs 252. Both layouts share each block clock. There is no independent power meter for either layout.

## Scope of the clock

We restored both models on the same RTX 4090 D and gave them the same CPU core. We alternated the leader by block and reversed the order in the second pass. One reader completed all 64 requests in a block before the other started. Clocks included PNG decoding, question preparation, inference, output conversion and synchronization. A CUDA graph could keep the launch schedule for a seen line width. The model had to read each image anew. Lines produced checked glyph packets, the larger reader emitted a token sequence. No cached questions, responses or recognition results crossed requests. Drawing the inspection page, writing archives and independent verification followed outside the request clock.

Restoration took 3.99 and 44.58 s, with 3,566 J for the joint setup. Four preparatory requests per reader took 1.42 and 2.43 s and 123 and 588 J respectively. We report these separately from resident operation. The process holding both readers used a peak 18,649,165,312 bytes of allocated GPU memory in one address space. The cumulative counter measured the entire GPU board, including the cost of keeping the idle reader resident. No idle subtraction was made. CPU energy, total workstation electricity and training are outside this measurement.

The result concerns short English answers available on a printed page. The models differ in size, objective and output space. These data cannot identify the contribution of any one of those differences, establish a general speedup in conversation or justify quoting 134-fold savings on a new workload.
