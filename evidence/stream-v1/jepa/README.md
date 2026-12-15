# Can a visual reader anticipate what changes when it sees the question?

Cover eight cells in a passage. A second reader can still tell us how the hidden positions look to it with and without the question. We train the first reader to predict that **change in representation** from the visible context. Both readers see pictures. A separate address returns the original marks, including marks with no assigned code.

On Chinese MLQA, the average over three runs rose from **44.3 to 53.0 correct out of 705**. The same change gave no reliable gain on the original or alternate printings of traditional Chinese passages. Even on Chinese MLQA, moving the target to the wrong part of the passage left the advantage of the correct correspondence uncertain. The [registered comparison](protocol.md) therefore keeps the existing reader as the default.

[Run in a browser](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=en&sample=ferry) · [两个中文读法](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=zh&sample=river) · [Checkpoints and API](../../../models/glyph-stream/prediction/) · [Train another reader](../ilm/adapt/)

## What the reader had to learn

[I-JEPA](https://arxiv.org/abs/2301.08243) predicts embeddings of hidden image regions. [VL-JEPA](https://arxiv.org/abs/2512.10942) predicts target text embeddings conditioned on visual and textual inputs. [TC-JEPA](https://arxiv.org/abs/2605.03245) examines text-conditioned visual prediction. [PIXEL](https://arxiv.org/abs/2207.06991) learns on rendered language. Here even the **question** enters as glyphs. The moving teacher sees the complete passage $p$. At covered position $i$ the target is

$$d_i=h_i(q,p)-h_i(\varnothing,p).$$

Both terms use the same 64 channels. The second pass keeps question length and removes question pixels and all explicit matches. For any vector depending only on the page and position, adding it to both states leaves $d_i$ unchanged. A shared association between question and passage shapes can survive the subtraction. Calling the resulting difference a pure measure of meaning would require further evidence.

The ordinary quotation loss sees the intact page. A second pass hides blocks, including every associated match feature. Its predictor estimates a direction without a spelling or answer label. In **Effect**, prediction gradients update the reader. In **Detached** they stop before the reader. Losses are otherwise matched, including forward computation and separate clipping. Three other runs per seed change the target. **Whole** uses the complete teacher state, **Same** stays on the same print, and **Displaced** moves the source address halfway round the passage. The cross-print conditions use the paired printing when available. All comparisons start from the same previously trained reader with the same answer curriculum.

## Returning the right interval and ink

Each entry gives the number of exact answers at seeds 604107, 604108 and 604109. Differences are average percentage points, paired within question and resampled over articles 10,000 times. Intervals describe article sampling at these three seeds. They do not quantify uncertainty over new training corpora, initial readers or other random seeds.

| Evaluation | Questions | Detached | Effect | Difference [95% interval] |
|---|---:|---:|---:|---:|
| Chinese MLQA |705|40, 46, 47|51, 57, 51|+1.23 [+0.05, +2.46]|
| English MLQA |498|156, 153, 158|161, 150, 148|−0.54 [−2.41, +1.34]|
| English, mixed print |376|138, 133, 136|133, 138, 134|−0.18 [−1.95, +1.51]|
| DRCD development |606|245, 249, 246|253, 244, 241|−0.11 [−1.90, +1.61]|
| DRCD alternate |606|69, 81, 70|76, 66, 70|−0.44 [−1.74, +0.82]|
| DRCD correct in both |606|58, 64, 58|61, 56, 58|−0.28 [−1.50, +0.91]|
| DRCD screened articles, both |144|14, 16, 14|14, 12, 13|−1.16 [−4.05, +1.43]|
| Chinese changed forms, both |176|0, 1, 1|1, 1, 2|+0.38 [0.00, +0.95]|

Against Detached, Chinese MLQA gained 19, 20 and 17 answers and lost 8, 9 and 13. Across these runs 32 questions improved on balance, 15 worsened. Effect beat Whole by 0.99 points [−0.14, +2.13] and Displaced by 0.57 [−0.33, +1.51]. Against Same the mean difference was zero. One positive lower bound against Detached cannot identify a benefit of the proposed target over those alternatives. The English comparisons passed the specified three-point preservation margins. Two required DRCD comparisons failed.

Erasing the question left 10, 10 and 14 exact replies in Chinese MLQA, and 18, 17 and 19 in English MLQA. Intact-minus-erased intervals were [+4.16, +7.71] and [+23.09, +31.12] points. A change of print kept 85, 82 and 80 DRCD address predictions fixed. In 31, 33 and 29 of those cases the reader stayed wrong. Against Same the two-print intervals included zero for both DRCD and changed Chinese forms. The 606 DRCD questions come from 125 development articles. The [prior exposure screens, input rights and split history](../page-encoder/glance/parallel/inputs.md) apply. These are repeated evaluation panels. No official DRCD test items are used.

## A useful training signal with a limited downstream effect

The following diagnostics use the same 21,062 English and 12,262 paired-print training positions per model. A gap compares the cosine with the local teacher effect against its displaced counterpart. Effective ranks use the entropy of centered spectral energy. All masks passed the test that changing the hidden strokes alone leaves the prediction unchanged.

| Model | English gap | Paired gap | Prediction rank, English / paired | Effect rank, English / paired |
|---|---:|---:|---:|---:|
| Effect |.156|.199|7.03 / 6.15|19.00 / 12.00|
| Detached |.054|.121|3.46 / 3.41|18.12 / 11.71|
| Same |.160|.191|7.40 / 5.75|19.11 / 11.88|
| Displaced |−.011|−.004|1.56 / 2.51|18.52 / 10.71|
| Whole |.014|.027|11.24 / 8.61|17.91 / 11.37|

These are matches to **effects** even when the model was trained to predict a whole state. The directions are predictable at the right locations on training material. The comparatively few directions used by the predictor and the small answer differences limit the interpretation.

## Cost and verification

All [15 final fits](fits/) completed 14,830 updates each. Together they processed 7,086,720 presentations and 940,906,175 covered positions. Each fit occupied one RTX 4090 D. Seven jobs ran paired fits on two cards and the last used one card. Summing across cards gives 9,195 training seconds and 1.119 MJ of whole-board counter changes. The moving copy, reader and prediction head total 780,036 parameters during training. The median fit took 614 training seconds with 2.26 GiB peak allocated memory. The earlier paired-print continuation without prediction took 236 seconds and 1.90 GiB. This historical cost comparison measures **2.61 times the training time** with prediction. An ordinary answer uses only the 381,666-parameter reader. Inspecting forecasts retains another 16,704 parameters. There is no inference speedup from this objective and no additional parameter reduction.

[Training record](jobs.json) · [Measured costs and probes](costs.json) · [Private-output digest](freeze.json) · [Image audit](verified.json) · [All panels](result.json) · [Independent recount](recount.json)

Before grading, all 101,280 outputs on 6,752 inputs were recorded, including 13,152 distinct returned pictures. The audit checked 3,234,421,305 legal interval scores and all returned strips. No top score tied. Detached at the first seed reproduced the earlier Together picture on 6,605 inputs and its exactness decision on 6,733. Their actual recorded outputs remain distinct.

The first grade stopped before writing any outcomes. A new host fallback font had changed six page renderings without changing their cell boundaries. The [per-process configuration](../../../research/fonts/recorded-print.conf) re-established the earlier font inventory. [Independent rendering](print.json) then reproduced all 1,203 original MLQA images and offsets. The same scorer ran on the same frozen predictions. No page or model was replaced. The [separate recount](../../../research/recount_ilm_prediction.py) reproduced all 229 intervals to within $6\times10^{-17}$. To replay on a system with the same historical font files, set `FONTCONFIG_FILE="$PWD/research/fonts/recorded-print.conf"` for that process.

The next question is whether predicting the visual identity of a query at the right location is useful when the answer requires finding two separate pieces on a [complete book page](../ilm/book/address/protocol.md).
