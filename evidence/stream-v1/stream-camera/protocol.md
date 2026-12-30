# Can one reading of the print serve several questions?

Readers often paste a screenshot into a conversation and change the question while keeping the page. On [whole articles](../printed-lines/) a trained line camera recovered ordinary print much more reliably than the older crop model. Only two of 149 questions had both a correct first passage and its exact answer. A [32M reader](../marked-evidence/) can follow printed passages in English. Does it benefit when the camera transfers an entire ordered visual stream to its language layers?

## One intervention

Use the same trained Root reader, phrase rules, eight learned replies, candidate addresses and decision rule. Replace only the way the page and the question reach the reader. Read complete lines with the fixed 1,983,104-parameter camera. Each proposed mark carries a location on the original plane. A session can re-use that observed stream, even when the original mark has no encoding. The answer remains either a learned choice or an addressed quote. The latter has two corresponding sets of pixels, the original cuts and the proposed reading. No recognition string, DOM, CSS, article identifier or answer list enters either camera. A live application must also accept text, symbol IDs and EQG directly without a photo or manual marks.

## New materials

[Miller et al.](https://proceedings.mlr.press/v119/miller20a.html) published the [SQuADShifts collections](https://modestyachts.github.io/squadshifts-website/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We use two collections absent from our earlier SQuADShifts studies. Keep the original private material local. Report only hashes, source order, aggregate outcomes and costs. Changes are whitespace normalization, browser presentation and preservation of individual glyph locations. These are public passages and questions. Exposure outside the specific training streams checked here remains possible.

The two inputs from [release 0777710](https://github.com/modestyachts/squadshifts-website/tree/077771091a3993f5310cabc98f24a41d067c36cf/datasets) are pinned before selection.

| Source | SHA-256 | Sections | Questions |
|---|---|---:|---:|
| New Wikipedia | `1d50a0ca4cdab88d038b52ea8a2d0510af6038d7f41a0a256b9659237769d0ee` | 1,581 | 7,938 |
| Reddit | `b4ac346dbf1816fdec80fdcf91d06a4b754fa51e47960fa8614a94f37ea42a4b` | 2,035 | 9,803 |

Read every source in original order. Use nonempty paragraphs of at most 1,200 Python characters with two distinct normalized leading questions of 1–240 characters each. Take exactly those first two, replacing each whitespace character by a space without changing indices. The only comparison key is NFKC, case fold, letters and digits. Drop duplicates of the paragraph and either question across the selected set. Exclude any paragraph sharing 47 consecutive normalized characters or an entire normalized passage with the filtered training passages of Joint or Root. Do not check whether any answer is short, easy, repeated or translatable to a code point. Answer metadata remains closed during selection, rendering and inference.

Within each source, rank by SHA-256 of the UTF-8 string `single-look/1/{source}/{article}/{paragraph}`, with source wiki then reddit and zero-based publisher indices. Take the first two admitted paragraphs per Wikipedia article and the first 96 admitted Reddit paragraphs across that collection. Keep any shortfall. For each article and each Reddit paragraph form a cluster. Use the next selected paragraph in order from a different cluster of the same source as a cyclic donor. No replacements after selection.

## Browser experiment

Render complete single-column pages and questions with the workstation's headless Chromium and local font files. Use desktop light DejaVu Serif (16 CSS pixels, 744 wide, device scale one) and mobile dark Lato Regular (18 CSS pixels, 390 wide, scale two). Neither family was in the line model's 24 training faces. Print each question separately, using the same device as its page. Store lossless screenshots. Obtain single-character boxes by measuring DOM ranges after font readiness, correcting for UTF-16 offsets, and keep them on the grading side only. Preserve line breaks due to wrapping. The intended intervention changes typography, width, scale and polarity together. This tests recognition on new rendered pages. It does not measure camera shake or handwritten text.

Run these methods on every pair, always as an uninterrupted two-turn session. Each method starts afresh.

* **Region** runs the earlier camera through Root on both pictured inputs.
* **Stream** asks Root using the proposed visual stream on both inputs, with cuts retained.
* **Typed** uses the same Stream observation for the page and a typed question.
* **Displaced** uses Stream with the donor's screenshot and the correct two pictured questions.
* **Clean** uses typed source and typed questions, computed once per pair. It measures the language system's limitations on this domain.

No labels or teacher outputs. One fixed network per role in each method. Count every failed reading, rendering, unsupported character or answer budget miss as zero, including later questions when a session has become invalid. Freeze answer packets before any answer or geometry scoring. Independently decode the outputs and verify their source correspondence. Use a serial 4090 D for the measured reader and compare the CPU application separately. Save actual timing for the original page and queries. Distinguish shared costs from amortized timings.

## Endpoint and deployment

Score the closest reference on normalized token F1 and exact match, per SQuAD rules for nonempty answers. Keep both questions, both devices and every admitted paragraph. Separately score quotation accuracy with a physical requirement. A correct quote needs exact wording and must enclose at least 80% of the nonspace character centres in a matching annotated span. At least 80% of the enclosed nonspace centres must belong to that same span. The camera's original boxes alone determine enclosure. A learned reply cannot earn a quotation credit. Unmappable text earns zero. Also report typography agreement, the proportion of both questions answered exactly and local spelling errors on normalized letters and digits.

Use all admitted questions with uniform weights and stratified cluster bootstrap intervals, resampling articles within Wikipedia and individual comments within Reddit with replacement. Keep all device and question repeats together, weight by the original number of questions within each source and report possible Reddit dependence across comments. Use 10,000 shared draws from PCG64(30270116), two-sided linear 95% percentile intervals. Report clustered estimates per source, by display and overall. Compare Stream to Region, Displaced, Typed and Clean. These are related contrasts without multiplicity adjustment.

Require at least 36 Wikipedia and 72 Reddit clusters. For an optional desktop reading mode, require a positive lower limit on pooled F1 and physical exact quotation over Region, a positive lower F1 limit over Displaced, at least 95% returned answers, no negative point F1 change from Region within either source and a pooled lower F1 limit above −0.06 versus Clean. No claim of a substitute for a larger model or for everyday photos follows. On failure keep the earlier study reader. On success verify CPU application parity on at least the first six selected paragraphs per source, including their images and original cuts, before recommending the mode. The typed route and ability to see the original ink must remain available.

Use one serial worker, one CPU core and no swap. Cap CPU stages at 11 GiB of host memory and GPU stages at 20 GiB host, below 23 GiB allocated on GPU 0. Cap each stage at 230 minutes and cumulative new storage at 8 GiB. Preserve failures and all older runs.
