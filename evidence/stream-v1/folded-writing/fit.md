# A recurrent visual writer trained on two billion action positions

[Specification](protocol.md) · [Measured sizes](inventory.md) · [Training study](trial.json) · [Full run](fit.json) · [Learning curve](curve.json)

A reader and a writer can reuse the same features without forcing the decoder to be narrow. In this model a four-block reader supplies the page. Six low-rank adaptations change how the writer sees it. Two distinct causal blocks take eight turns, with a different history for each turn. A pen can point back to the image, including a mark that has no character code.

The writer has **4,207,846** fitted parameters. Together with the existing 17,049,148-parameter reader, including its line camera and spelling path, the design uses 21,256,994 learned scalars. This is one for every 100.09 in the local Qwen3-VL-2B-Instruct comparison. The parameter count excludes the larger visual writer that supervised training, the glyph inventory and working memory. Sharing matrices reduces storage. Each use of a matrix still requires computation.

## Training

The complete course made 165,707 AdamW updates on 34,164,584 presentations. It accumulated 2,004,016,578 active target decisions, including repetitions. Each decision can represent a glyph, a pointer or a stop. This count differs from a count of distinct examples, training tokens or words.

One RTX 4090 D completed the run in 5.324 hours (19165.8 seconds). Peak allocation on the device was 4.30 GiB. Host memory peaked at 7.31 GiB in the training service, with one CPU core and no swap. The board energy counter advanced by 5.667 MJ (1.574 kWh). This includes all activity on the board during the recorded interval and excludes host energy, prior data preparation and teacher fitting.

The terminal checkpoint restored all learned writer parameters. The same frozen reader supplied the page, and the optimizer had reached the prescribed step for every trainable tensor. The run ended with SHA-256 `6f61fd91d2ec8526765c82aabeffea789df8f4a59bc7a07d1442e5c4b2a7e0a0`.

## Scope

The next test is autonomous writing. A learner can predict a continuation when given the right history and fail after one error in its own handwriting. The [news comparison](news.md) uses intact free outputs and keeps earlier translation, stopping and reading checks. Size and the training curve provide no estimate of quality on these tasks.
