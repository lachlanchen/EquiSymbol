# A whole technical report on one CPU

We asked [24 questions](questions.json) twice, first from typed text and then from a picture of the same question. The application used the complete PDFs and saw no proposed answer, hidden PDF transcription, page hint or supplied crop. It built a visual index once per document, kept five pages in a cache for the two longer papers, and reopened source bytes to verify selected ink.

| Report | Pages | Indexed regions | Unreadable | Page in five | Short answer | First page and answer |
|---|---:|---:|---:|---:|---:|---:|
| [PURO](https://arxiv.org/abs/2608.27370) | 63 | 1,126 | 2 | 6 | 4 | 4 |
| [Representation study](https://arxiv.org/abs/2610.39302) | 37 | 773 | 0 | 3 | 2 | 1 |
| [I-JEPA](https://arxiv.org/abs/2301.08243) | 17 | 355 | 1 | 5 | 4 | 2 |

All counts are out of eight questions per report and were identical for both formats. All 24 printed questions were transcribed exactly in one typeface. The two runs agreed on every question's page and answer credits. The model returned 16 quotations and eight learned choices per format. All answers are tentative. The first page criterion only checks the page of the top passage. It does not require that the supporting statement be inside that passage.

The first credited pictured [question](examples/hit/question.png) asked how many GPUs the project used in Phase 2. The returned [96](examples/hit/answer.png) is visible in the [PURO report](https://arxiv.org/pdf/2608.27370#page=6). The first [miss](examples/miss/question.png) asked which model the project aimed to match. The system returned [1](examples/miss/answer.png). These four images are [native application outputs](examples.json) selected by original question order within each outcome. No paper pages or full response archives are distributed.

The [study design](whole.md) was set before asking. We wrote the questions after reading the reports and scored against short-answer aliases. These three papers illustrate the task. They cannot establish generalization. The [independent development comparison](README.md) gives a broader estimate. Page indexing took 83, 51 and 22 seconds on one CPU core. Median typed follow-ups took 0.85, 1.04 and 0.54 seconds. The [run record](whole.json) contains all 48 query times. The [score record](actual.json) preserves each decision, including the misses.

On four separate training papers the [delivery check](delivery.json) matched all 15 answers and their entire evidence packets to the in-memory reader. A symbol-ID list and the anonymous EQG tape reproduced the first request on each paper. A fresh command-line process reproduced all outputs on the first paper. These comparisons check transport and page restoration only.
