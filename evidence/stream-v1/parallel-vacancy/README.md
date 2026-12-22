# Which questions can the page answer?

[Method](method.md) · [Registration](protocol.md) · [Conditional likelihood in Lean](theory.md) · [Model](../../../equisymbol/parallel_vacancy.py) · [Program](../../../equisymbol/read_matched.py) · [All scores](grade.json)

![Weekend bus information](../quote-or-silence/desk/travel/page.png)

The notice names the departure gate and gives the last departure time. It does not state a fare. The reader had [previously offered “weekend”](../unbound-ink/) in reply to the fare question. Here is what the new model released from the same pictured notice.

| Where does it leave from? | When is the last bus? | How much is the fare? |
|---|---|---|
| [![North gate](../quote-or-silence/desk/travel/0-answer.png)](../quote-or-silence/desk/travel/0-answer.eqg) | [![Five in the afternoon](../quote-or-silence/desk/travel/1-answer.png)](../quote-or-silence/desk/travel/1-answer.eqg) | Withheld |

Both PNGs match the [actual returned bytes](decisions.json). The four authored notices had appeared in earlier tests. On all six presentations the reader released the right region for all eight supported questions and refused all four unsupported ones. Three photographic presentations still spelled one room number with a letter O in place of zero. The supporting marks and secondary spelling can disagree.

## Two decisions that matter

A page may have the answer and the model may still choose the wrong words. We estimated separately the probability of an answer being present and of the predicted span being right given presence. The policy releases a quotation when the probability of a correct location meets or exceeds that of absence. It leaves the earlier proposal and its spelling frozen.

On a shared page, asking which of two questions is supported removes a constant offset in the evidence. The [proof](theory.md) explains why that comparison alone cannot set an absolute refusal threshold. We paired an answerable and an unsupported question on 4,155 pages, using the [published Chinese rendering](https://huggingface.co/datasets/real-jiakai/chinese-squadv2/tree/5ba5df5f19fe63b5a779a17494b51d6a92c4f54b) of [SQuAD 2.0](https://arxiv.org/abs/1806.03822) beside the English page. The two editions yielded 7,410 sets of four images. The translations are machine assisted, may change the meaning, and are dependent on the English originals.

* Natural used only the separated course of 46,401 questions (232,005 presentations in 3,630 updates).
* Parallel added 43,896 translated readings (451,485 presentations in 7,060 updates).
* Matched used the same training data and order as Parallel, with the within-page loss and a penalty for changing the preference across languages.

We fitted all three terminal decision layers, each with 1,707,426 parameters. Gathering the representations from the earlier visual reader and fitting the three layers took 179 seconds on one RTX 4090 D. This excludes training the earlier reader and pretraining the multilingual language layers. All use a single seed.

## Refusals gained and correct answers lost

Balanced accuracy averages exact location among supported questions and refusal among unsupported ones. A correct pair requires both on the same page. Hit counts include only what the policy actually released. The evaluations reuse earlier panels.

| Panel | Supported / unsupported | Hits kept / possible | Correct refusals | Matched | Parallel | Natural | Pairs right / possible |
|---|---:|---:|---:|---:|---:|---:|---:|
| SQuAD | 4,058 / 4,180 | 2,860 / 3,208 | 3,684 | 79.31% | 79.50% | 79.34% | 2,268 / 3,644 |
| SQuAD JPEG | 4,058 / 4,180 | 2,893 / 3,238 | 3,690 | 79.78% | 79.80% | 79.60% | 2,296 / 3,644 |
| DuReader | 460 / 587 | 76 / 113 | 552 | 55.28% | 55.23% | 55.54% | 1 / 3 |
| DuReader JPEG | 460 / 587 | 75 / 113 | 554 | 55.34% | 55.26% | 55.09% | 1 / 3 |
| Chinese M2QA | 2,676 / 1,784 | 606 / 1,108 | 1,452 | 52.02% | 52.51% | 51.62% | 344 / 1,784 |

On M2QA adding parallel data improved the score by 0.90 percentage points (95% interval −0.08 to 1.90). Adding the matched objective changed it by −0.49 (−1.09 to 0.10). The corresponding pair totals were 307, 345 and 344. Neither proposed change passed its test. Matched did beat the earlier compact reader by 17.02 points (15.42 to 18.58), and the stronger zero-threshold proposal comparison by 5.64 (4.35 to 6.89). These latter comparisons change more than the matched loss. Intervals use 10,000 paired draws by article. In the earlier unmatched stratum of 748 M2QA questions the Matched score was 50.00%. Other training exposure, including pretraining, remains uncertain.

Matched passed none of the five requirements to keep 90% of the reader's correct locations on the main panels. On supplemental answerable pages it retained 313/389 and 322/389 in English and 146/244 and 140/237 in Chinese. We keep it as a research model. The [recount](recount.json) verifies 376,170 decisions across 25,078 readings of 14,769 questions, with all 1,106 intervals identical.

The separate warm [timing comparison](grade.json) uses the earlier 8B reader on short pictured pages. On 256 requests per language the spelling-and-refusal advantage was 25.39 points in English and 24.61 in Chinese. Full speed ratios were 73.39 (68.49 to 78.15) and 82.99 (77.87 to 88.65). Both miss the 100-fold criterion. Excluding capped comparisons leaves English unchanged and reduces Chinese to 80.91. [Training](fit.json), [all inputs by count](source.json), [original emission checks](seal.json) and [decisions on the authored pages](decisions.json) are public. Research weights and corpus records remain local.
