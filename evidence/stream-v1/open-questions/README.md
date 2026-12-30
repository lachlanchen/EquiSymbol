# The ordinary conversation usually exceeds a short-answer budget

We asked 96 MKQA questions in three language variants (English, simplified Chinese and traditional Chinese as used in Taiwan) and four ways in representation. Each call started a new conversation. The two Chinese requests differed in all 96 groups. The model had no examples or answer-format instruction. A correct fact inside a long answer can count as a mention only if the response stops within 192 decisions. These are strict application diagnostics using the supplied aliases. They do not measure full factual accuracy.

| Representation | Stopped / 288 | Mentions en, zh-CN, zh-TW | All mentions | Decisions | Output glyphs | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Vision, rendered question | 102 | 23, 6, 5 | 34 | 50,107 | 121,098 | 1,572.2 |
| Exact symbols from the same ink | 9 | 3, 0, 0 | 3 | 55,219 | 133,433 | 1,439.0 |
| Photograph, independently printed | 104 | 25, 6, 4 | 35 | 50,662 | 122,347 | 1,619.2 |
| Photograph with a proposed reading | 112 | 29, 8, 4 | 41 | 50,136 | 118,718 | 1,638.4 |

None of the 1,152 replies matched a whole alias. All 288 short symbol prompts preserved the exact spelling and took the symbol route. Time improved by a factor of 1.093 (95% group bootstrap 1.070 to 1.115), but 279 reached the cap. The change in mention rate was −10.76 percentage points (−14.93 to −6.94). For the printed questions, the camera supplied 262 identical and 22 changed readings. Four had no proposal and kept the photograph alone. Mentions changed from 33 to 38, 1 to 2 and 1 to 1 in those strata. Across the whole panel the change was +2.08 points (−0.35 to +4.86). Only two groups contained a credited mention in all three languages in that condition. Neither change qualified for deployment.

Long explanations are a plausible source of lost credit. We retained every capped reply with its original status. A separate concise response task could test that explanation with the same reader and writer. This test supplies no evidence that the native reader independently knows these facts. All conditions use the pretrained Qwen3-VL-8B-Instruct companion. Prior exposure to this public benchmark is unknown.

See the [design and data licence](protocol.md), [source inventory](questions.json), [serial run](responses.json), [input and feedback checks](seal.json), [paired results](result.json) and [independent recount](check.json). The response job took 6,379 seconds with one CPU and one RTX 4090 D. Summed request times exclude startup and archival work. The recount agrees on all 1,152 observations and the largest numerical difference is below 1.4 × 10⁻¹². Local copies of all questions, replies and images are private.
