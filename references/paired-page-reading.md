# Reading two facts from one Chinese article

EquiSymbol answered 99 of 128 unmodified questions with the reference span after a single-GPU update, compared with 58 for the previous chat. A masked assessment of complete meaning on the first question of each page gave 57 of 64 after training and 56 before. The largest measured gain was in returning the requested fact concisely. [Training protocol](../research/vision-paired-reading.md) · [Decision and grades](../evidence/multimodal/paired-reading/decision.json)

| Measure | Previous chat | Updated chat |
|---|---:|---:|
| Exact answer, CMRC (64 questions) | 22 | 47 |
| Exact answer, DRCD (64 questions) | 36 | 52 |
| Both questions exact, same page (64 pages) | 15 | 38 |
| Requested span present and sibling span absent (128 questions) | 103 | 108 |
| Complete meaning, first question (64 pages) | 56 | 57 |
| Explicitly identified insufficient evidence with an unrelated page (64 questions) | 24 | 24 |
| Exact on a second typeface and line width (32 first questions) | 16 | 26 |

The paired 95% bootstrap interval for the exact-match gain was +23.4 to +40.6 percentage points, resampling articles. For complete meaning it was −3.1 to +6.3 points. One model reader saw the question, source passage, reference and anonymized answer and credited longer supported replies. Two first answers gained complete credit and one lost it. On the 32 re-typeset questions the previous chat returned zero exact answers when the image was removed. [Output recount and first gains and losses](../evidence/multimodal/paired-reading/recount.json) · [Secondary layout protocol](../research/vision-paired-layout.md)

## What changed in the answers

Asked why Nüwa became a folk deity, with the association with marriage already stated in the question, the previous chat supplied “生育之神”. The updated chat answered “人類始祖”, as the passage states. In the ordinary browser chat, a second question about the ancient clan leader used the same uploaded image and received “女媧”. The selected exchange is the first gain in complete meaning in source order. The public response record includes every generated token and the digest of its predicted ink. [Browser exchange](../evidence/multimodal/paired-reading/browser.json) · [HTTP replay, including previous answers](../evidence/multimodal/paired-reading/http.json)

Other changes affect wording alone. Both “坡鹿是东南亚特有的一种鹿。” and “东南亚” correctly locate Eld’s deer, but only the second matches the reference span. One real regression concerned alcohol and mercury thermometers. The earlier model correctly described thermal expansion. The updated reply, “測量溫度的標誌”, omitted the principle. On unrelated pages 40 of 64 replies still lacked an explicit evidence-based refusal. [All 384 generated responses and token IDs](../evidence/multimodal/paired-reading/article-outputs.jsonl.gz)

## Training and serving

Two original questions with different answer spans shared each of 1,536 training pages, 768 each from CMRC and DRCD. The words of the passage appeared as pixels. The user questions and reference answers supplied supervision. All 3,072 questions were unique under normalization. The training, calibration and evaluation partitions shared zero normalized titles, passages, selected questions or image digests. In two training pairs a stricter removal of punctuation made one answer a substring of the other. The 64 evaluation pages came from the official development releases. Exposure during the upstream model’s pretraining is unknown. [Data and licenses](training-materials.md) · [Partition audit](../evidence/multimodal/paired-reading/source-recount.json)

The same Qwen3-VL-2B-Instruct backbone runs the chat. A residual trained from the book checkpoint supplies short factual answers when a learned classifier selects it. The earlier classifier for insufficient evidence takes precedence. Both classifiers reuse the same multimodal features. Generation receives only the conversation and uploaded pixels. The new residual has 888,497 trainable parameters. Its 768 optimizer updates took 269.9 seconds on an RTX 4090 D, with 7.61 GB peak allocated GPU memory and 0.0178 kWh of whole-board energy. Fitting the selector took a further 42.1 seconds. The backbone stays in memory during inference. Across 192 matched requests per system, the old and new configurations generated 2,671 and 2,026 tokens in 68.0 and 67.2 seconds, respectively, in one timed pass. [Fit](../evidence/multimodal/paired-reading/fit.json) · [Selector](../evidence/multimodal/paired-reading/gate.json) · [Serving configuration](../models/vision-chat/page-evidence.json)

All 24 earlier book answers reproduced token for token, chart and science answering remained at 40/48, and pictured translation character F2 remained 0.390 on 24 sentences. These checks support deploying the update for Chinese article reading. General conversation, historical interpretation without a source and independent human judgments remain outside this evaluation. [Chat instructions](vision-chat.md)
