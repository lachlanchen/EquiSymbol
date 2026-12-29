# Where a compact reader helps a larger writer

The small reader can improve an answer without giving the writer a single word. It chooses which lines to enlarge. On 256 photographed [DuReader_vis](../document-eye/) questions, this raised normalized exact answers from 20 with a uniformly reduced page to 46 with the same image budget. Increasing the uniform budget gave 35. These are paired results on the development pages already used to assess the compact reader. The strongest condition still missed 210 questions.

## Controlled views

The writer saw the original colour regions in page order and an image of the question. It received neither a transcript nor the compact reader's draft. The local Qwen3-VL-8B-Instruct backbone and frozen Ink update were the same across the six main views. The last row removes the update. [The guide](geometry.md) used the [81.93M-parameter reader](../document-eye/)'s probability at each site and the resolution of the original marks. The competing density filter set every probability to one. The [protocol](protocol.md) fixes the filters, enrollment and scoring.

| Image presented to the writer | Page budget | Exact after normalization | Literal | Mean LCS F1 | Capped | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|
| Question-guided bands | 896 | 46 | 38 | .392 | 3 | 1.150 |
| Whole page | 896 | 20 | 17 | .271 | 9 | .843 |
| Whole page | 2,560 | 35 | 30 | .322 | 10 | 1.477 |
| Density bands | 896 | 12 | 9 | .280 | 4 | 1.225 |
| Bands for the next question | 896 | 25 | 21 | .306 | 3 | 1.100 |
| Next page | 896 | 0 | 0 | .099 | 0 | .950 |
| Original writer, whole page | 896 | 17 | 14 | .286 | 33 | 1.209 |

All rows have 256 questions. LCS F1 is normalized character overlap in order. A partial match can be a wrong answer. Scores require a complete reply. Relative to the smaller whole page the guide gained 28 exact answers and lost two, a 10.16 percentage point difference (paired 95% limits 6.25 to 14.06). Against the larger whole page it gained 13 and lost two, a 4.30 point difference (1.56 to 7.42). Mean F1 gains against the two whole-page budgets were .120 [.087, .154] and .070 [.040, .100]. F1 also increased against density, planning for the next question and using the next page. All contrasts use the same 10,000 resamples. Their intervals are individual.

## Costs and use

The letter image budget concerns page positions. The question has its own budget. Mean used page positions were 896 guided and 2,511 wide. The guided mean charges 308 ms for an independently timed call of the released optical reader through readback, plus 19 ms for planning, 44 ms for input encoding and 779 ms for generation. The wide comparison charges the writer on the whole page without the guide. These sums omit cold load and interface export. They are a comparison of component costs. The guided mean was .327 s lower than wide (paired limits .224 to .431 s lower) and .307 s higher than the smaller whole page.

One RTX 4090 D ran the 1,792 answers with one host core and zero process swap. The run took 1,854 s including 60.7 s for loading. Peak allocated device memory was 18.74 GB. The board counter advanced 420 kJ over the run. The [backbone](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) alone has 8.77B parameters. This gain in selected views does not reduce the writer's weights.

The views agreed on a nonempty normalized answer 93 times. Only 33 of those answers were correct. [Aligning written marks](../reading-trace/) helps locate matching shapes but did not give a reliable correctness signal. Keep both views available for inspection in the [document reader](../../../docs/document-reader.md).

The [generation receipt](generate.json) and [physical checks](seal.json) precede the [answer comparison](result.json). A [separate recount](recount.json) reproduces all 1,792 grades and 24 paired intervals to within six parts in 10¹⁷. The image and answer ledgers remain private.
