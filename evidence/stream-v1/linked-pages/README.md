# Which page should the reader answer first?

[Try the two train notes](examples/) · [Original failure](../mixed-reading/examples/) · [Study plan](protocol.md) · [Data](sources.md) · [Learning rule](learning.md) · [Results](result.json) · [One request at a time](individual-score.json)

**Two receipts can require four different readings of the same information.** Show A then B or B then A. Ask for their totals in display order or in reverse. Every answer must contain both amounts. A reader that always starts on the left or always copies the larger number cannot pass all four when the totals differ.

We asked in English and Chinese with the [original photographs from CORD v2](https://github.com/clovaai/cord) (Park and colleagues, NAVER, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Each split has 50 pairs of photos. Each pair gives two sets of four, one per language. We count a set only if **every** reply gives the two complete totals in order on separate lines and ends naturally. We keep punctuation. Unresolved references stay in the denominator and fail. The development and test keys support up to 96 and 90 such sets respectively. Test phrasings were outside the new training schedule. Earlier exposure in Qwen is unknown.

| Reader | Dev sets /100 | Test sets /100 | Both languages, test /50 | Two lines /400 | Exact /400 | One photo /200 |
|---|---:|---:|---:|---:|---:|---:|
| Starting reader | 0 | 0 | 0 | 162 | 48 | 154 |
| Answer training | 67 | 59 | 28 | 400 | 277 | 169 |
| Plus latent prediction | 64 | 56 | 25 | 400 | 274 | 167 |

The three right columns count individual test responses. Answer training gained 67 percentage points on development (95% paired interval 55 to 78) and 59 on test (46 to 72). The trained reader solved 29 of 50 test sets in English and 30 of 50 in Chinese. Resampling kept the two languages and all presentations of each pair together.

## What the reader learned

The same visual writer handled every case. Each photograph occupied a cell in the question stream, with its own full visual grid. There was no price extractor or constrained decoder. A prediction had to pass through the actual glyphs before the next writing step.

We continued [Prediction](../visual-dialogue/) from its last weights twice with the same data, order and schedule. Each fit updated the same 6,225,920 parameters on Qwen3-VL-2B-Instruct, keeping the 2,127,532,032 backbone parameters fixed. Both use the same number of parameters at inference as Prediction. The private application also includes a 16,205-parameter page detector.

The 2,048 training groups comprised 1,024 receipt pairs drawn from 776 usable CORD training photos, 512 passage pairs, 256 book pairs, 128 chart pairs and 128 illustrated science pairs. Each group contributed all four combinations. Both fits alternated training on these groups with rehearsal on earlier tasks. Neither saw an answer on the travel notes.

For the second fit we also predicted the difference between representations of the two pages seen separately. The [contrast](learning.md) cancels any effect that depends only on photo order or only on the question. The [formal argument](../../../research/formal/LinkedPages.lean) and [kernel checks](proof.json) give a reason to measure this dependence separately from correctness.

On 76 test sets with distinct first decisions, correct first choices across all four requests rose from 24 to 61 in both fits. Correct whole sets in that subset rose from zero to 48 with ordinary answer training and 46 with the prediction term. Even the starting reader showed a positive average interaction on all 76 sets. Following a change in the directive is compatible with getting the answers wrong. The auxiliary loss yielded three fewer sets on each full split (difference −3 points, interval −7 to 0). We found no added benefit. See the [first-action measurements](margins.json).

## Transfer and limits

The starting reader solved no four-way set in any of three other collections. Answer training solved 8 of 256 on photographed passages, 3 of 64 on books, and 29 of 128 on printed [SciQ](https://huggingface.co/datasets/allenai/sciq) questions. The first two tests recombine earlier materials. The 256 [SciQ questions](sources.md) (Welbl, Liu and Gardner, CC BY-NC 3.0) exclude known repeats of the training questions. They test paired choices, a different task from answering freely.

All 13 earlier measures stayed within the specified two-point decline limit. Some fell. On 1,170 ARC Challenge questions, the same answer training raised the typed count from 410 to 747 and reduced the photographed count from 833 to 824. On photographed Chinese MGSM, complete short answers rose from 19 to 44 of 250 while the more permissive last-number count fell from 110 to 102. These earlier panels cannot establish generalisation to fresh questions.

## Resource cost

We used one RTX 4090 D. Source preparation took 328 s after an earlier unsuccessful preparation pass of 267 s corrected the definition of a pair. Projection took 1,090 s on one core. The GPU trial took 27 s. Building a shared cache took 1,313 s and 338 kJ of whole-board energy. It stored 44,452,861,648 bytes including two isolated readings per training pair. The shared cache covers 8,192 requests, 10,760,096 padded positions and 102,836 answer decisions per pass.

Both continuations took 2,048 updates. The two training loops took 1,075 and 1,066 s (whole runs 1,093 and 1,084 s). Board counters recorded 293 and 292 kJ. Peak allocated GPU memory was 10.12 GiB each. Each update occupies 24,911,960 bytes on disk. These figures exclude the cost of the original model and prior training. [Resource records](records/) preserve the original receipt digests and replace machine-specific project roots in binding names.

## The actual application

We repeated the 800 two-photo calls separately with each of the starting reader and the ordinary continuation. The same ordered glyphs and visual positions reached the model. The app used segmented replay and the ordinary greedy writer, without a user-specified reading or position. [All twelve travel answers](examples/) are available, including the four from the extra loss. Both new readers still reversed the destinations. A useful receipt reader can fail on a question that interleaves text and pictures.

| One request at a time | Starting | Answer training |
|---|---:|---:|
| Development, sets /100 | 0 | 65 |
| Test, sets /100 | 0 | 59 |
| Test, both languages /50 | 0 | 28 |
| Exact test replies /400 | 50 | 275 |
| Same displayed marks as batch /800 | 728 | 784 |
| Restore, seconds | 6.13 | 3.69 |
| Median, milliseconds | 230 | 275 |
| 95th percentile, milliseconds | 298 | 330 |
| Answering all 800, seconds | 185.40 | 215.81 |
| Decisions | 8,788 | 11,851 |
| Peak GPU allocation, GiB | 4.31 | 4.33 |
| Board energy during receipt pass, kJ | 49.96 | 56.26 |

The single-request gain was 65 points (53 to 76) on development and 59 (46 to 72) on test. Wall times cover the reader call with the input already open. Including file handling and logging, the passes took 224.33 and 254.85 seconds respectively. The energy interval includes that work. Both readers completed every answer, with the new reader writing more. Restore order was fixed and filesystem caches can affect the result.

This qualifies the update for a local two-page option. The ordinary reader remains available for all tasks. The underlying book and photographic fits remain local. The [public edition](../public-reader/) uses the original backbone with a public camera and can reopen the example questions without those fits.

[Training code](../../../research/linked_pages/) · [Original counterfactuals](margins.md) · [Browser records](individual.json) · [Application protocol](individual.md)
