# Do visual readings change the assistant's answers?

[Reading layer](../) · [Protocol](plan.md) · [Browser](../use.md)

The same 79.52-million-parameter native assistant read 172 articles twice each and translated 256 sentences. It stayed close to its typed scores when the input was a sequence of separate printed rectangles. On continuous pages its answers depended strongly on the image reader. **The independently trained camera retained many more English answers under noise.**

These are repeated [passage](../../visual-selection/) and [translation](../../exams/) materials. The three reading models saw the same training segments. We selected the four-table reader on [development positions](../choice.json) before generating these answers. Every projected rectangle received a top character, including uncertain and unrepresented shapes. We supplied no page addresses, crop labels or character codes to the projection. The assistant used only its own trained language weights, a fixed chat frame and greedy generation. It wrote a free answer without a list of alternatives. Inputs, original output symbols and decoded glyphs remain in the local archives.

## Reading two questions per article

The first number in each language counts normalized exact answers with a natural stop. The second counts articles for which the assistant got **both** right. The question is typed except in the row marked both printed.

| Input to the native assistant | English answers / 192 | Articles / 96 | Chinese answers / 152 | Articles / 76 |
| --- | ---: | ---: | ---: | ---: |
| Typed | 92 | 20 | 33 | 5 |
| Separate rectangles, nearest mean direction | 7 | 0 | 17 | 2 |
| Separate, dense | 92 | 20 | 29 | 4 |
| Separate, four tables | 92 | 20 | 31 | 4 |
| Separate, four tables with teacher | 92 | 20 | 32 | 5 |
| Both printed, four tables | 89 | 18 | 30 | 3 |
| Projected different article | 1 | 0 | 0 | 0 |
| No article | 2 | 0 | 0 | 0 |
| Continuous page, camera | 68 | 11 | 20 | 2 |
| Continuous, cuts read by four tables | 56 | 7 | 27 | 2 |
| Damaged page, camera | 68 | 11 | 20 | 2 |
| Damaged, cuts read by four tables | 13 | 0 | 21 | 2 |

On separate rectangles the paired change in both-correct rates against the nearest mean was +20.83 percentage points in English (95% interval +13.54 to +29.17) and +2.63 in Chinese (0 to +6.58). The registered joint requirement of two positive lower limits **failed**. Against typing the respective differences were 0 and −1.32 points. Both questions still defeat the assistant on most articles even with a typed prompt.

On the separate English articles the four-table reader made 48 edits in 51,289 positions. It made 534 in 24,642 Chinese positions. With both question and article printed it also made 134 edits on 9,097 English question positions and 102 on 2,219 Chinese positions. On [automatically segmented pages](../../visual-selection/camera/) the English error rate rose to 5.01% clean and 22.28% damaged, against 1.58% for the original camera in each case. The corresponding Chinese rates were 7.57% and 11.58% against 2.98% and 2.96%. These are continuous renderings of real text under controlled changes. The estimates do not measure phone photographs or unfamiliar editions.

## Translation

There were 64 OPUS and 64 FLORES pairs in each direction. Values are mean character F-scores on the original scale, where one is a perfect match. Partial overlap alone does not establish that a reply preserves the meaning.

| Source | Into English | Into Chinese |
| --- | ---: | ---: |
| Typed | .5464 | .2546 |
| Nearest mean direction | .4759 | .0190 |
| Dense | .5463 | .2529 |
| Four tables | .5479 | .2529 |
| Four tables with teacher | .5461 | .2529 |
| Projected different sentence | .1823 | .0175 |
| No sentence | .0142 | .0085 |

Against the nearest mean, the four-table reader gained .0720 into English (95% interval .0528 to .0926) and .2339 into Chinese (.2042 to .2650). Both lower bounds are positive. Against typing, the changes were +.00146 (−.0035 to +.0068) and −.00168 (−.00379 to −.00004). We did not set a translation equivalence margin. The selected reader scored .5805 and .3070 on OPUS and .5152 and .1989 on FLORES, in English and Chinese respectively. It gave only two exact English and zero exact Chinese translations. Two missing source typeforms remained in the Chinese-output comparison.

### Accounting

The [inputs](inputs.json) preceded the [joint answer release](freeze.json). Of 5,920 logical calls, repeated prompts reused 936 reading and 1,165 translation responses within that release. A single 4090 D ran the 3,819 distinct calls and visual projections in 135.88 s including setup, with 1.53 GB peak allocation. No prompt required left trimming. The [independent readback](confirmation.json) checked the emitted surfaces and byte sequences, including 139,329 positions. The [score recount](verification.json) rederived 54 contrasts and 8,008 numerical fields of the [full result](result.json), with largest absolute difference below 3.34 × 10⁻¹⁶. Intervals use 10,000 paired resamples of articles or sentence pairs. They do not include training-seed variation.
