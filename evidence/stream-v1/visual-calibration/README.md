# Quoting a page or leaving an answer blank

[Question and trial design](protocol.md) · [Equations and proofs](decision.md) · [Earlier reader](../quote-or-silence/) · [All results](grade.json) · [Recount](recount.json) · [Program](../../../equisymbol/read_selectively.py)

The [astronomy notice](../quote-or-silence/desk/notice/page.png) says where the club meets. It announces a lecture and gives no speaker's name. The reader returns the [original location](../quote-or-silence/desk/notice/0-answer.png) in response to the first question. In response to *Who will give the lecture?* it withholds [a plausible-looking mistake](../quote-or-silence/desk/notice/2-answer.png). If we type the whole notice instead, the same reader issues that mistake.

![Notice page](../quote-or-silence/desk/notice/page.png)

| Input | Proposed location | Proposed lecturer |
| --- | --- | --- |
| Page image | ![An answer copied in the original marks](../quote-or-silence/desk/notice/0-answer.png) | ![The topic instead of the lecturer](../quote-or-silence/desk/notice/2-answer.png) |
| Decision | Release | Withhold |

The [four public notices](decisions.json) are authored examples. For each of six forms of input, all eight supported questions retained the right ink. Text, tokens and glyphs kept all eight spellings but caught only one of four unsupported questions. Rendered page inputs caught two of four and spelled seven of eight answers correctly. The [zero in the room number](../quote-or-silence/desk/notice/0-spelling.png) became the letter O. Readers can keep the original ink alongside a transcription.

## Two questions about the same page

The reader must return an exact source interval and decline a matched question with no answer. A change to its decision rule took the number of successful English pairs from **55 to 1,499 of 3,644** on clean images and from 64 to 1,613 under JPEG compression. These pairs share paragraphs. The full English evaluation spans 866 pages from 35 articles. The estimated changes on pairs are +39.63 and +42.51 percentage points, with 95% intervals of [36.50, 42.83] and [39.43, 45.77].

One learned probability estimates that the question has an answer. A second distribution locates an interval conditional on the existence of an answer. We multiply the odds of presence by the probability of the proposed interval, then compare this with a cutoff selected from the physical marks of the question. If both probabilities describe the same population correctly, the product is the odds of a correct interval against absence. The identity needs no independence assumption. A probability error on unfamiliar print can change the release decision. Eleven [Lean results](proof.json) formalise the decision and the role of grouping, including a case where pooling reverses a preference.

A half-count estimate used 2,468 distinct question shapes from 83,148 training records. Calibration used just 89 and 33 correct proposals among 658 questions, giving ranks seven and two. The groups inferred from the marks matched all 382 English labels and 274 of 276 Chinese labels. Two Chinese questions went to the English group. Applying the fitted cutoffs using the recorded labels instead changed none of the 658 release decisions. The [fit](fit.json) has 2,470 additional values over the 45,807,071-entry reader. No new language or camera weights were learned.

| Sample | Positive / absent | Exact locations retained / available | Refusals on absent | Balanced location score | Change from old rule, points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| SQuAD clean | 4,058 / 4,180 | 2,787 / 3,054 | 2,586 | 65.27% | +26.51 [24.79, 28.21] |
| SQuAD JPEG | 4,058 / 4,180 | 2,784 / 3,081 | 2,739 | 67.07% | +27.69 [26.13, 29.26] |
| DuReader clean | 460 / 587 | 100 / 116 | 427 | 47.24% | +2.38 [0.88, 3.91] |
| DuReader JPEG | 460 / 587 | 100 / 114 | 426 | 47.16% | +3.37 [1.78, 4.95] |
| M2QA Chinese | 2,676 / 1,784 | 760 / 924 | 742 | 35.00% | +0.32 [−0.53, 1.18] |

The score averages exact location on supported questions and refusal on absent ones. The resampling units for the 10,000 draws were articles for SQuAD and DuReader and passages within domains for M2QA. Only three DuReader pairs were eligible, with zero complete successes. On M2QA paired successes fell from 188 to 185 of 1,784. These collections were examined before this study. The [earlier design](../quote-or-silence/protocol.md) records the admission and exclusion rules.

**The retention requirement failed.** On a separate 512 supported questions in each language, the rule released 300/342 and 316/363 correctly located English answers and 171/204 and 169/203 Chinese answers on the two prints. All four rates were below 90%. On M2QA the grouped conditional mass alone gave 45.24% balanced accuracy. Better refusal on one collection did not transfer reliably to another.

### Separating the two changes

| Clean sample | Common hit cutoff | Grouped hit cutoff | Common product cutoff | Grouped product cutoff |
| --- | ---: | ---: | ---: | ---: |
| SQuAD | 38.77% | 65.07% | 61.68% | 65.27% |
| DuReader | 44.86% | 44.84% | 47.24% | 47.24% |
| M2QA | 34.68% | 34.66% | 35.01% | 35.00% |

Using a visually assigned cutoff on the earlier hit score alone reproduces most of the English gain. The two changes have a large interaction. The results give little support to the claim that the product itself explains the English improvement.

The earlier [passage and question screen](../quote-or-silence/) leaves zero SQuAD questions, 1,032 DuReader questions and 748 M2QA questions. On the remaining clean Chinese pages the new and old scores were 47.21% and 44.84% for DuReader and 36.27% and 36.15% for M2QA.

## When is a hundredfold difference measurable?

The [registered comparison](protocol.md) used **time per warm request**. For each language we issued one supported and one unsupported request on each of 128 passages. Half the passages came from an earlier timing comparison. The other half had previously been scored by the compact model. We ran both systems afresh on all 512 questions using the same clean page pixels and the same typed question, with no page cache. The clock covers image decoding, question processing and production of a reply. It excludes offline preparation, loading, warm-up and writing the research archive. The 8B model has a 96-token limit. No response hit it. Exactly matching a reference spelling after removing whitespace and correctly refusing each contribute half the score. On this comparison the compact reader returns a glyph stream as well. The larger model is not scored on the location of its evidence.

| Collection | Reader spelling / refusal | Qwen3-VL-8B-Instruct spelling / refusal | Scores | Times in seconds | Ratio [95%] | Change in points [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQuAD | 82 / 81 | 63 / 70 | 63.67% vs 51.95% | 2.177 vs 244.614 | **112.38** [104.37, 121.16] | +11.72 [3.91, 19.53] |
| M2QA Chinese | 42 / 60 | 37 / 38 | 39.84% vs 29.30% | 2.010 vs 257.751 | **128.26** [117.55, 140.49] | +10.55 [4.29, 16.80] |

Both pooled comparisons meet the registered time and spelling margins. The time ratios in the first and second halves were 116.86 and 108.07 for English, 125.99 and 130.51 for Chinese. The **second English half alone** has a speed interval of [97.02, 120.71] and a score difference of +10.94 points [−0.78, 22.66]. Resampling passages describes question mix, not variation between machines or repeats. Chinese exact answers remain scarce at 42 of 128. A general model can answer many kinds of questions outside this reader's single task.

| One RTX 4090 D | [Compact](reader.json) | [8B system](general.json) |
| --- | ---: | ---: |
| Model and decision values | 45,809,541 | 8,767,123,696 backbone + 4,044,182 camera |
| Restore (seconds) | 5.21 | 63.33 |
| One warm-up request (seconds) | 3.72 | 3.39 |
| Peak allocated GPU bytes | 376,260,608 | 18,372,039,680 |
| All 512 timed calls (seconds) | 4.186 | 502.365 |
| Whole board through the measured run (kJ) | 1.21 | 142.79 |

The board readings include restoration, warm-up and archive preparation during the runs. They can include other activity. A [training-only check](probability.json) covered 28,534 marks before enabling the narrower CUDA computation. All 512 [newly executed proposals](seal.json) matched the earlier positions, pixels, spellings and decisions, with probability drift below 4.77 × 10⁻⁷. A separate reduction recovered 225,702 decisions and 793 interval checks with zero numerical discrepancy. The archive audit initially compared bare identifiers with filenames including the packet extension. A correction to filename checking and a separate import fix to the example program required no new production outputs.

## Run the research reader

The [source](../../../research/visual_calibration/) uses the private fitted state from the [earlier training](../quote-or-silence/) and its own visual calibration. The public repository contains code, addresses, aggregate evidence and the authored notices. It does not redistribute the training state, private pages or answers. On the research installation, run from the repository root with a new output directory.

```bash
python -m equisymbol.read_selectively \
  --image evidence/stream-v1/quote-or-silence/desk/notice/page.png \
  --question-text 'Who will give the lecture?' --out lecture-check
```

Use `--text`, `--glyphs` or `--tokens` in place of the image. The question accepts each form too. Withheld replies leave no answer or spelling file. The failed retention check leaves this method optional.
