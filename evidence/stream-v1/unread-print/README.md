# The reader choice transfers to other pages

On **392 additional questions** an image classifier selected EquiSymbol Lines 187 times and Qwen3-VL-2B-Instruct 205 times. The system returned 245 stopped exact answers. Lines alone gave 133, Qwen alone 224. The classifier gained 43 answers and lost 22 against Qwen. The net gain was **5.36 percentage points** with a paired 95% interval from 1.53 to 9.18. All three registered comparisons passed, as did the minimum frequency of native reading.

[Design](protocol.md) · [Fit on other materials](../ink-choice/) · [Additional sources](roster.json) · [Exposure check](screen.json) · [Display settings](media.json) · [Generation](emit.json) · [Packet replay](seal.json) · [Results](result.json) · [Recount](check.json)

## Where the gain came from

| Input | Asked | Lines | Qwen 2B | Selected | Other page |
| --- | ---: | ---: | ---: | ---: | ---: |
| English news | 92 | 67 | 61 | 67 | 0 |
| English reviews | 96 | 65 | 50 | 65 | 1 |
| Chinese news | 24 | 0 | 4 | 4 | 0 |
| Chinese reviews | 20 | 0 | 3 | 3 | 0 |
| Photographed documents | 32 | 0 | 23 | 23 | 1 |
| RICO screens | 32 | 1 | 25 | 25 | 2 |
| ZH_DocVQA | 64 | 0 | 34 | 34 | 2 |
| Film posters | 32 | 0 | 24 | 24 | 0 |
| **All** | **undefined* | **undefined* | **undefined* | **undefined* | **undefined* |

English screen questions accounted for the entire improvement. The classifier chose Lines on 187 of 188. In aggregate this gave 132 correct answers against Qwen's 111. For all 44 Chinese screens and all 160 original images the classifier chose Qwen. Chinese screen reading remains weak. Only seven of 44 answers matched. Chinese questions about the original ZH_DocVQA images were typed, and 34 of 64 matched. The collections, questions and image layouts differ.

For the control we left each question unchanged and replaced its page with another in the same collection. An answer still received credit against the original references. Of 245 original successes only four survived this replacement. Two misses became hits. The difference was 60.97 percentage points [56.38, 65.56]. Against Lines on the actual pages the gain was 28.57 points [25.51, 31.63]. Intervals resample whole questions within collections in their observed proportions, with 10,000 draws. A different daily workload could yield a different ranking.

## What the readers saw

We excluded the previous 288-passage reservation before ranking. The screen candidate lists yielded 192 English and 44 Chinese passages from separate documents. Searching 9,258,002 pretraining records excluded three English news passages. The supervised screen excluded no additional passages. One English article failed the rendering checks. We took the first of the two questions about each retained passage. Chromium printed the passage and question separately in 20-pixel Noto Sans or Noto Sans CJK SC. In the other four collections the reader saw a picture and a typed question. We excluded previously measured and repeated pictures by file and decoded pixels, and checked the new pictures against the 4,096 training images. No transfer claim presumes knowledge of what the general model saw in pretraining.

We repeated the 232 passage questions with the ink and background intensities of both pictures reversed. All 232 branch choices survived reversal. The returned glyph packets agreed on 214. Scoring each screen once per polarity gave 139 correct in dark ink and 138 in light ink. The primary total counts each passage once under the original assignment.

## Cost and verification

The three readers ran separately on the same RTX 4090 D. Summed request wall time was 23.32 seconds for Lines, 88.75 for Qwen and 71.55 for the selector with its chosen reader. This last change saved 19.4% against Qwen. On the 160 original pictures the selector increased the observed time from 56.7 to 59.7 seconds. This comparison excludes 10.95 seconds of common restoration and does not isolate cache or order effects. Both readers were resident. Peak allocated GPU memory was 5,442,120,704 bytes.

The first checker stopped because it read the stored view and method in reverse order. The [correction](https://github.com/lachlanchen/EquiSymbol/commit/a6c3a5d4) added an explicit address comparison. All 1,800 outputs and 1,304 distinct saved packets passed on the unchanged generation archive. Recomputing the selector on CPU produced no changed choices. Independently generating the chosen arm on the original page gave the same scored answer as its fixed counterpart in every case. The score recount recovered every registered interval and the decision.
