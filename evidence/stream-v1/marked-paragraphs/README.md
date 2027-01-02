# Which drawing did the question ask for?

On paragraphs with four drawings the new reader returned the right pixels for both questions in both arrangements on **235 of 338 pages**, up from 181 for the earlier reader. The same test with two drawings went from **143 to 172 of 256 printings**. The gain depends on which question the model sees. Combining two questions in the training loss gave no measurable extra benefit.

[Study design](protocol.md) · [Held articles and illustrations](../ink-in-context/printing.md) · [Theory](interaction.md) · [Outcomes](result.json) · [Independent check](check.json)

## Four drawings per paragraph

**338 printings**, 1,352 individual calls, 307 linked groups. The proposals included both required locations and their exact pixels in both orders on 334 printings. The unedited controls produced candidate drawings on 0 printings.

| Selection | Right | Empty | Partner | Other | EN | ZH | DE | ES | All four | Reversed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier reader | 992 | 0 | 164 | 196 | 89 | 33 | 29 | 30 | 181 | 3 |
| Writer score | 861 | 0 | 173 | 318 | 52 | 37 | 17 | 20 | 126 | 2 |
| Before | 519 | 0 | 519 | 314 | 0 | 0 | 0 | 0 | 0 | 0 |
| After | 1170 | 0 | 72 | 110 | 101 | 62 | 45 | 39 | 247 | 0 |
| Change | 1151 | 0 | 70 | 131 | 96 | 61 | 42 | 39 | 238 | 0 |
| Paired | 1139 | 0 | 66 | 147 | 95 | 58 | 41 | 41 | 235 | 0 |

Paired had 88 gains and 34 losses against the earlier reader. In 147 of its 213 missed calls, the selected drawing answered neither question. The remaining 66 selected the other question’s drawing. The proposed regions could have supported all four right choices on 334 of the 338 pages. The error therefore extends well beyond the four pages with a required crop missing or imprecise. The detector proposed three drawings on nine pages in each order. Some of the missed drawings were distractors.

## Two drawings per paragraph

**256 printings**, 1,024 individual calls, 128 linked groups. The proposals included both required locations and their exact pixels in both orders on 244 printings. The unedited controls produced candidate drawings on 0 printings.

| Selection | Right | Empty | Partner | Other | EN | ZH | DE | ES | All four | Reversed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier reader | 779 | 0 | 225 | 20 | 88 | 55 | — | — | 143 | 9 |
| Writer score | 697 | 0 | 305 | 22 | 64 | 27 | — | — | 91 | 2 |
| Before | 502 | 0 | 502 | 20 | 0 | 0 | — | — | 0 | 0 |
| After | 844 | 0 | 160 | 20 | 108 | 65 | — | — | 173 | 7 |
| Change | 851 | 0 | 152 | 21 | 103 | 69 | — | — | 172 | 3 |
| Paired | 847 | 0 | 154 | 23 | 103 | 69 | — | — | 172 | 5 |

Right, Empty, Partner and Other count individual calls. Partner means the location answering the other question. Language totals count only printings on which both questions were right after both placements. Reversed counts printings on which all four answers selected the other question’s drawing. We require the exact location and the original pixels in each case.

## What carried over?

| Paired compared with | Gains on four | Losses | Δ all four (pp) | Gains on two | Losses | Δ all four (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier reader | 88 | 34 | 15.98 [10.18, 21.92] | 48 | 19 | 11.33 [3.91, 19.14] |
| Writer score | 125 | 16 | 32.25 [26.47, 37.91] | 87 | 6 | 31.64 [23.44, 39.84] |
| Before | 235 | 0 | 69.53 [64.60, 74.41] | 172 | 0 | 67.19 [59.38, 75.00] |
| After | 16 | 28 | -3.55 [-7.42, 0.29] | 13 | 14 | -0.39 [-5.47, 4.69] |
| Change | 6 | 9 | -0.89 [-3.20, 1.22] | 4 | 4 | 0.00 [-2.34, 2.73] |
| Opposite question | 235 | 0 | 69.53 [64.60, 74.41] | 172 | 5 | 65.23 [56.25, 73.44] |

Each difference is in percentage points of complete printings with a 95% interval from 10,000 resamples of linked articles. Repeated typefaces and cross-language article links stay together. The last row grades the same choices against the opposite questions. No adjustment for multiple comparisons.

The preregistered Paired choice meets the criterion for selecting one drawing. With the question withheld no printing passed all four calls. A simpler readout using the scores at the end of the prompt (After) had the highest observed complete count in both sets. Its advantage over Paired on four drawings is uncertain. Changing the training objective alone from Change to Paired lost three complete pages on balance. We kept the designated readout for the [application test](../glyph-studio/protocol.md).

## What we trained

The reader received the complete page, the script of the surrounding print, and one typed question. A detector proposed drawing locations, and a camera read the intervening print. The combined strip retained actual source pixels in the original layer. Each drawing entered the proposed reading directly as a temporary mark. The numerical comparison used a fixed projected [4B body](../answer-runs/) and the [Shared register](../open-quote/). The output is a selection from the proposals. The task specifies one drawing in advance. It does not test voluntary stopping or a spontaneous choice between ink and words.

The earlier comparator uses its archived answers on the same renderings. Writer score uses the first-step logit of the drawing in the current writer. Before and After use a weighted sum of the same 1,152 query–key scores, either before or after the question. Change takes their difference. Paired adds a two-question assignment loss during training. Each question still gets a separate decision at test time.

All 3,472 [training pages](capture.json) supplied both questions to all four readouts. They share the same fitted reader but each has 1,152 new fitted weights and the same number of fixed scale values. The camera read 5,254 images including the controls. The GPU saw 9,320 prompts in the [measurement](observe.json). Observing these heads gave the same original first-step logits on 150 checked prompts. The [pixel replay](reopen.json) verified 11,880 condition records. The independent count checked 192 intervals.

| Readout | Optimizer steps | Last objective | Gradient norm | File bytes |
| --- | ---: | ---: | ---: | ---: |
| After | 150 | 0.14079 | 9.78e-6 | 18940 |
| Before | 150 | 0.91196 | 2.04e-3 | 18940 |
| Change | 150 | 0.14118 | 1.84e-6 | 18940 |
| Paired | 150 | 0.16959 | 3.16e-6 | 18940 |

| Stage | Elapsed s | CPU s | Peak host MiB |
| --- | ---: | ---: | ---: |
| [capture](capture.json) | 2448.32 | 2445.58 | 2304.3 |
| [observe](observe.json) | 249.83 | 233.98 | 7320.0 |
| [fit](fit.json) | 22.74 | 22.39 | 1663.1 |
| [freeze](freeze.json) | 47.40 | 47.31 | 964.5 |
| [reopen](reopen.json) | 56.12 | 56.03 | 914.5 |
| [result](result.json) | 2.39 | 2.35 | 1028.9 |
| [check](check.json) | 0.52 | 0.50 | 660.7 |

One core per stage with swap disabled. The measurement used one RTX 4090 D. The [fit](fit.json) ran on the CPU. The scale and parameter counts above describe the decision layer alone.

All four L-BFGS fits stopped at the 150-iteration limit. The residual estimate $50\|\nabla F\|^2$ for remaining improvement in the regularized training objective was about $2.08\times10^{-4}$ for Before and below $5\times10^{-9}$ for each of the others. This uses the [convexity inequality](interaction.md) in exact arithmetic with a measured double-precision gradient. Selection from the stored scores agreed throughout at replay. The largest absolute score difference was $8.89\times10^{-15}$ or less.

These are repeated tests on articles with real questions, historical drawings and experimentally constructed layouts. The tests distinguish places on a page. They cannot establish recognition of the character, its date or its meaning. A missing drawing is unrecoverable by this selector. The 594 plain controls produced no proposals here. Performance on a new photographed book or handwriting needs a separate test.
