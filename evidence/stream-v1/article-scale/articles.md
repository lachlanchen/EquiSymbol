# Full articles before any model answers

[Decision rule](protocol.md) · [Publisher and training addresses](sources.json) · [Overlap and page fingerprints](pages.json) · [MRQA data](https://github.com/mrqa/MRQA-Shared-Task-2019)

The training material comes from NewsQA. The original short reader received 70,116 questions from this collection. Restoring each complete article around those passages leaves 60,564 questions for learning how to compare parts of an article. We excluded 9,493 outside the article length range, one outside the question length range and 58 without full print coverage. An answer address never determines the fields of view.

Of 638 development documents, 267 were excluded by the historical and training overlap check, 103 by length and one by print coverage. Nine lacked two qualifying questions with disjoint answers. The remaining 258 were screened against 9,258,002 pretraining records. We removed another 34 documents with at least one shared run of 47 normalized characters. This text screen covers the project's recorded material. The original multilingual network may have encountered other copies.

**224 articles and 448 questions** remain. Each article has two recorded prints and one stream of glyphs. Only the hashes and the counts are public. The earlier 128 documents remain a separate transfer check. The number of questions whose answers lie entirely beyond the first field of view is measured only after collecting predictions.
