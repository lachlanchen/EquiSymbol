# What one GPU-trained visual chat model answers on public questions

A Qwen3-VL-2B-Instruct backbone and its EquiSymbol adapters answered 340 different public questions without examples or answer choices supplied by the evaluator beyond those in the original task. Forty of the Chinese reading questions were also presented with only a rendered passage and a typed question. The four registered checkpoints each generated 380 replies. Training paused at update 6,253 for serial evaluation on one RTX 4090 D. The runs archived the exact generated token IDs, free replies and stop conditions. [Registration and complete results](../evidence/public-qa-v1/)

| Zero-shot task | Stock Qwen | Update 3,000 | Update 5,760 | Half language residual at 5,760 |
|---|---:|---:|---:|---:|
| Chinese XQuAD text, exact span | 49/120 | 64/120 | 60/120 | 63/120 |
| Same task on 40 pictured passages, exact span | 11/40 | 20/40 | 19/40 | 21/40 |
| Chinese MGSM, answer on its own final numeric line | 25/100 | 11/100 | 18/100 | 30/100 |
| Chinese MGSM, final number extracted from a stopped reply | 59/100 | 51/100 | 49/100 | 64/100 |
| English ARC-Challenge, requested label alone | 1/120 | 48/120 | 49/120 | 5/120 |
| English ARC-Challenge, identifiable choice in a stopped reply | 95/120 | 97/120 | 100/120 | 95/120 |

The half-strength adapter retained the entire visual merger and multiplied each trained language residual once at its output. It improved the strict arithmetic score by 19 percentage points relative to update 3,000 (paired 95% interval 8 to 30), while exact compliance with the short science answer format fell by 35.8 points (interval −44.2 to −27.5). The gate for a general deployment failed. The task-specific gains do not establish broad parity with Qwen.

The science content comparison was added after inspection showed that Qwen often repeated the correct option in full. It credits a bare label, exact full option wording, or a leading label followed by its matching full option. Contradictory or ambiguous wording receives no credit. The original strict scores remain the primary format result. On the reading task a useful answer can also lose exact match. For the photographed passage with the reference 生理疼痛, the half-strength model wrote 造成生理疼痛. Character-level F1 on the 40 images was 0.680 for stock, 0.764 at update 3,000, 0.723 at update 5,760 and 0.738 at half strength. [Content recount](../evidence/public-qa-v1/arc-content.json) · [All grading rules](../research/public_qa_score.py)

The source scan covered 1,045,356 records across overlapping local training manifests. It screened normalized questions and passages plus English translations where available, discarded two ARC source matches and enrolled by source hash. It can miss paraphrases. The base model's original pretraining corpus cannot be audited by this test. Text and image use the same forty questions for the modality comparison; the headline text column also includes eighty other passages. The intervals resample questions and do not account for shared source articles. The image condition uses clean typesetting, so its scores do not extend to camera photos, damaged historical inscriptions or handwriting. Four batched generations per arm were also repeated through singleton inference; 14 of 16 produced identical token sequences. [MGSM](https://github.com/google-research/url-nlp/tree/main/mgsm) · [XQuAD](https://github.com/google-deepmind/xquad) · [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc)

## Reproduction

On a provisioned EquiSymbol installation, restore the published inputs with `python -m research.fetch_external_chat --conversation-data`. This verifies the original public source bytes, selection, input PNGs and answer-reference file, and reconstructs the scaled adapter. Regenerating the training-source overlap census additionally requires the original local corpora. The dated releases of MGSM, XQuAD, ARC, OpenAssistant and the IFEval scorer are pinned by digest. The original grader runs with `python -m research.public_qa_score`; the separate science audit uses `python -m research.public_qa_choice_audit`. The original protocol and run receipts identify the normalization, prompts, reply caps, source hashes and backend. [Preparation](../research/public_qa_data.py) · [Evaluation runner](../research/public_qa_run.py)

## Training on human follow-up questions

A new stage trained the same 7,966,385 parameters on 768 distinct human-reviewed OpenAssistant conversation trees. Half of the targets followed an earlier exchange. English supplied 512 targets and Chinese supplied 256. Each of 256 optimizer updates also included one example from the earlier visual-language curriculum. The stage processed 98,131 supervised tokens in 56.3 seconds inside the training loop. Serving the 31,879,660-byte adapter requires the 2.14-billion-parameter backbone and visual alphabet. [Source cohort](../evidence/dialogue-stage-v1/sources.json) · [OpenAssistant dataset](https://huggingface.co/datasets/OpenAssistant/oasst1) · [Training ledger](../evidence/dialogue-stage-v1/training.json)

| Independent measurement | Stock Qwen | Before dialogue training | After dialogue training |
|---|---:|---:|---:|
| IFEval strict prompt compliance | 42/64 | 33/64 | 33/64 |
| IFEval strict prompt compliance with natural stop | 32/64 | 25/64 | 23/64 |
| IFEval strict individual instructions | 80/105 | 72/105 | 66/105 |
| Replies reaching 512 tokens on IFEval | 20/64 | 21/64 | 28/64 |
| Chinese exact text / pictured reading | 49/120 · 11/40 | 60/120 · 19/40 | 60/120 · 20/40 |
| Identifiable English science choice | 95/120 | 100/120 | 98/120 |
| Chinese arithmetic, last number in a stopped reply | 59/100 | 49/100 | 48/100 |
| Held human reply, full-history bits per target token | 2.888 | 2.309 | 2.285 |

Across 46 held conversation trees (4,891 target tokens, seven Chinese trees), full history improved the probability of the supplied reply for all three models. The new stage saved an average of 0.033 bits per token per tree relative to its parent (paired 95% interval 0.023–0.045). In free writing the adapted model gained five strict instruction-following prompts and lost five. Its difference from stock was −14.1 points (interval −25.0 to −3.1). These data support improved likelihood on human continuations and leave the general production criterion unmet. The public IFEval implementation checks specified constraints. Neither its scores nor the continuation likelihood establish factual correctness on unrestricted questions. [Official IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) · [All outcomes](../evidence/dialogue-stage-v1/scores.json)

A fresh Chinese browser interaction used an authored bus timetable outside those training corpora. The passenger had to arrive three minutes before departure. For a 14:12 arrival the adapter answered 14:13 instead of 14:18. When the passenger changed the arrival to 14:19, the adapter chose the 14:18 departure and 14:35 arrival; the first valid service was 14:27 to 14:44. Both HTTP replies came from the published checkpoint, preserved the conversation and produced native ink. These two errors motivated a separate paired-table experiment. [Original screenshot, inputs and outputs](../evidence/dialogue-stage-v1/desk/)

The workstation chat exposes the fixed dialogue adapter under **Human dialogue · experimental**. The reply limit is selectable up to 512 tokens, and the page marks an incomplete generation. The browser sends the actual image and complete alternating history with each request. [Dialogue stage and complete response archives](../evidence/dialogue-stage-v1/)
