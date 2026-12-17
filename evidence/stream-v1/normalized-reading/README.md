# Keeping the depth of a visual reader

[Design](protocol.md) · [Proof and scope](theory.md) · [Training check](reduction.json) · [Decision](decision.json) · [Earlier readers](../evidence-geometry/)

The compact twelve-layer reader recovered much of the loss from reducing the network to four layers. It spelled **237 and 252 of 512 answers** on the two prints of the bilingual panel. The six-layer reader spelled 229 and 241. The gains came from Chinese fiction. On English comments the compact reader lost seven and five answers. Both readers use less than one percent of the comparison generator's learned entries.

**Bound remains the default.** The new reader failed one of the two-question safeguards and took longer on both prints. Its extra eight layers relative to the four-layer student also used more parameters and received a different initialization. This comparison cannot isolate depth alone.

## What compression preserved

[Deep](../evidence-geometry/deep.json) compresses a sequence of visual marks to phrases and applies twelve contextual blocks. Each block in Project and Mean keeps eight attention heads and 704 intermediate units. Both use the same masks computed on 917,841 training positions and replace the mean contribution of deleted channels. Project additionally predicts what the surviving channels can explain about the missing contribution. The [normalization calculation](theory.md) weights positions where even a small residual error could be amplified.

On the next 128 training batches, Project made a smaller local squared error than Mean on all 24 projections, each supplied with Deep's input. Before further training it located 2,328 of 3,985 answers, against 1,536 for Mean and 2,850 for Deep. Both [Mean](mean.json) and [Project](project.json) then completed 32,388 updates, each visiting the 335,002 training questions three times with 45,842 paired examples per traversal. This reduced the difference between the two initializations. The registered advantage over Mean did not hold on either print.

## Complete reader comparison

[Development](development.json) uses the earlier 385 articles. The [second panel](fresh.json) reuses the previous reservation. Its bilingual estimate includes 128 English comments and 128 Chinese passages. There are two questions per article. Each cell gives exact **locations / spellings / articles with both locations correct**. The last number counts articles. A reader can choose the right location while misreading a glyph there.

| Reader | Development sans | Development serif | Bilingual sans | Bilingual serif |
|---|---:|---:|---:|---:|
| Denominators | 770 / 770 / 385 | 770 / 770 / 385 | 512 / 512 / 256 | 512 / 512 / 256 |
| Bound | 457 / 426 / 152 | 456 / 450 / 149 | 244 / 229 / 72 | 242 / 241 / 68 |
| Posterior | 425 / 395 / 131 | 419 / 417 / 126 | 215 / 203 / 57 | 217 / 216 / 56 |
| Deep | 504 / 472 / 186 | 530 / 525 / 198 | 279 / 260 / 88 | 271 / 270 / 78 |
| Mean | 477 / 442 / 159 | 495 / 489 / 175 | 254 / 237 / 70 | 250 / 249 / 66 |
| Project | 487 / 451 / 165 | 501 / 495 / 176 | 256 / 237 / 73 | 253 / 252 / 66 |

Collection totals give **locations / spellings** for each reader and correct answer text for Qwen3-VL-2B-Instruct. Qwen is a separate comparison. Its prompt asks for only the quoted answer. The [original generator results](../evidence-geometry/generator.json) apply to the same pages. The 37 Wikipedia articles missed the minimum enrollment of 64. German is a transfer test. The [selection and exposure limitations](../evidence-geometry/documents.md) apply throughout.

| Source | Print | Questions | Bound | Posterior | Deep | Mean | Project | Qwen |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| en-reddit | sans | 256 | 162 / 148 | 137 / 126 | 181 / 164 | 156 / 141 | 157 / 141 | 90 |
| en-reddit | serif | 256 | 162 / 161 | 138 / 137 | 172 / 171 | 154 / 153 | 157 / 156 | 104 |
| en-wiki | sans | 74 | 51 / 47 | 48 / 44 | 57 / 52 | 54 / 49 | 54 / 50 | 34 |
| en-wiki | serif | 74 | 54 / 53 | 50 / 49 | 57 / 56 | 56 / 55 | 57 / 56 | 29 |
| zh-writing | sans | 256 | 82 / 81 | 78 / 77 | 98 / 96 | 98 / 96 | 99 / 96 | 8 |
| zh-writing | serif | 256 | 80 / 80 | 79 / 79 | 99 / 99 | 96 / 96 | 96 / 96 | 7 |
| de-writing | sans | 128 | 11 / 8 | 6 / 5 | 23 / 19 | 11 / 11 | 11 / 10 | 7 |
| de-writing | serif | 128 | 12 / 12 | 12 / 12 | 27 / 26 | 14 / 14 | 16 / 16 | 9 |

These differences subtract the named reader's result from Project, in percentage points. Each 95% interval resamples documents within source, keeping the two questions together. The bilingual pool gives equal weight to its two collections. Positive values favor Project.

| Subtract | Print | Locations | Spellings | Both located |
|---|---|---:|---:|---:|
| Bound | sans | 2.34 [-0.98, 5.86] | 1.56 [-1.56, 4.88] | 0.39 [-4.30, 5.47] |
| Bound | serif | 2.15 [-0.98, 5.27] | 2.15 [-0.98, 5.27] | -0.78 [-5.08, 3.52] |
| Mean | sans | 0.39 [-1.56, 2.54] | 0.00 [-1.95, 1.95] | 1.17 [-1.56, 3.91] |
| Mean | serif | 0.59 [-1.56, 2.93] | 0.59 [-1.56, 2.93] | 0.00 [-2.73, 2.73] |
| Deep | sans | -4.49 [-7.62, -1.37] | -4.49 [-7.62, -1.37] | -5.86 [-10.55, -1.17] |
| Deep | serif | -3.52 [-6.45, -0.59] | -3.52 [-6.45, -0.59] | -4.69 [-8.60, -0.78] |
| Posterior | sans | 8.01 [4.30, 11.91] | 6.64 [3.13, 10.35] | 6.25 [1.17, 11.33] |
| Posterior | serif | 7.03 [3.13, 10.94] | 7.03 [3.13, 10.94] | 3.91 [-1.17, 8.98] |

Project passed both development comparisons and the per-collection loss limits. In the bilingual serif comparison its lower limit for locating both answers was −5.078125 points. The prespecified floor was −5. The point estimate was −0.78. Moving that floor after measurement would change the decision. The lower limits for the gain from a real question over erasure were 36.72 and 36.13 points. Project remained behind Deep on both the single-answer and the paired measures.

## Operating cost

[Project and Mean](release.json) each contain 17,978,588 floating-point entries plus 3,145,728 learned assignments. Project's total of 21,124,316 is 1/100.71 of the generator's 2,127,532,032 entries. Its files including the visual alphabet and fonts occupy 109,022,682 bytes. This count excludes the runtime. The fitted reader uses its own camera, vocabulary and pen. For a contiguous quotation it can return the page pixels directly. The generator also supports open-ended replies.

The reduction took 133.90 s on one RTX 4090 D. Subsequent training took 916.06 s for Mean and 922.96 s for Project. Peak allocated device memory for each training run was 8,171,416,064 bytes. The corresponding board counter changes were 265.95 and 267.25 kJ. These numbers exclude prior training of Deep, host energy and model development.

The timing order and prompts follow the [original comparison](../evidence-geometry/). Each median pass covers 64 independent requests, with three passes on the same device. Each reader takes the original PNG and question through to the extracted region and spelling. A pass ratio divides Qwen's median pass time by the reader's, while a typical ratio compares median single-request times. The two can differ when a generator runs to its output limit. The [prior analysis](../evidence-geometry/stability.json) reports this dependence. Repeat counts use the original criterion, including numerical checks on the readers. The new readers used ordinary execution. Bound used Focus.

| Reader | Print | Pass s | Median ms | p95 ms | Pass ratio | Typical ratio | Repeats |
|---|---|---:|---:|---:|---:|---:|---:|
| Bound | sans | 0.2331 | 3.62 | 4.89 | 94.55 | 42.44 | 190/192 |
| Bound | serif | 0.2072 | 3.26 | 4.19 | 117.54 | 60.90 | 192/192 |
| Posterior | sans | 0.2575 | 3.93 | 5.46 | 85.59 | 39.12 | 192/192 |
| Posterior | serif | 0.2621 | 3.82 | 6.16 | 92.93 | 51.97 | 192/192 |
| Deep | sans | 0.2980 | 4.62 | 5.70 | 73.98 | 33.26 | 192/192 |
| Deep | serif | 0.3189 | 5.12 | 7.07 | 76.35 | 38.79 | 192/192 |
| Mean | sans | 0.2654 | 4.04 | 5.15 | 83.06 | 38.00 | 192/192 |
| Mean | serif | 0.2906 | 4.47 | 6.08 | 83.79 | 44.45 | 192/192 |
| Project | sans | 0.2883 | 4.42 | 5.73 | 76.47 | 34.77 | 192/192 |
| Project | serif | 0.2986 | 4.51 | 6.38 | 81.56 | 44.05 | 192/192 |
| Qwen | sans | 22.0439 | 153.67 | 1111.74 | 1.00 | 1.00 | 192/192 |
| Qwen | serif | 24.3512 | 198.55 | 1174.81 | 1.00 | 1.00 | 192/192 |

The first offline verification stopped before scoring. It required CPU and GPU working buffers to have the same size. The [verifier](../../../research/normalized_reading/grade.py) now checks the two sizes against the earlier [Deep execution](../evidence-geometry/development-freeze.json). CPU construction used 135,671,470 auxiliary bytes and CUDA execution with captured graphs used 194,441,694. All other inventory fields must match exactly. The GPU files for [development](development-freeze.json) and the [second panel](fresh-freeze.json) remained unchanged.
