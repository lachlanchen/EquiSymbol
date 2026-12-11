# Training one visual language model across books, pictures and dialogue

The long run starts from the Qwen3-VL-2B-Instruct visual backbone and EquiSymbol's historical formation adapter. The same decoder receives typed requests, uploaded images and rendered text. It predicts vocabulary symbols and a 16 × 32 picture of the next symbol. For a training preview, select **Training preview** in the workstation chat. The response details include the weight digest and generated token IDs. [Workstation chat](http://127.0.0.1:8182/?model=training)

![The training checkpoint translates a Chinese sentence in the workstation chat](../evidence/multimodal/long-vision/preview.png)

The screenshot records an early checkpoint's answer to a typed translation request. It preserved the book, its colour, the recipient and the promise to return it. It rendered 明早 as “tomorrow” and lost “morning.”

## Learning and data

The language residual adds a rank-32 matrix product to the attention output and feed-forward output in each of the last 16 language layers. Four visual merger projections have the same update. For an original projection (W), the new term is (BAx). Initializing (B=0) preserves its function before training, and the gradient with respect to (B) can be nonzero on the first update. The earlier pictured embedding and output adapters also receive gradients. Full inference uses 2,135,498,417 parameters. Training updates 7,966,385 of them, about 0.37%. The underlying language and vision abilities come from a pretrained model.

| Local training source | Eligible records |
|---|---:|
| OPUS-100 English–Chinese parallel sentences | 867,905 |
| Chinese Alpaca and English Dolly instructions | 59,407 |
| Adjacent paragraphs in 94 PG-19 training books | 44,118 |
| CMRC 2018 Chinese passage questions | 9,270 |
| Chart questions | 4,095 |
| Historical entries and original dictionary images | 3,709 |
| Science questions with images | 3,007 |
| **Total** | **991,511** |

A complete traversal of each source uses a deterministic permutation. Examples are interleaved by task. Translation alternates target language and typed or pictured source. The book task shows the previous paragraph as an image, and the Chinese passage task shows the article with a typed question. After 64,000 examples the mixture gives more positions to books and translation. Sampling frequencies differ, so total presentations and distinct source records are separate quantities. The audit verified both language sides against the official OPUS validation and test files and checked 10,675 encoded training image paths. [Source audit](../evidence/multimodal/long-vision/sources.json)

## Measuring checkpoints

The budget is 320,000 optimizer updates of four examples or seven days of active work, whichever comes first. Each example contributes mean answer-token cross entropy and a weighted next-symbol ink loss. AdamW accumulates gradients on a single GPU. The trainer atomically saves weights, optimizer moments, input cursor and cumulative counts. The local workstation service reserves GPU 1 and leaves GPU 0 available for interactive replies. The journal and the live training section in the chat show its progress.

Development evaluation uses 12 questions in each of seven domains, with free decoding on three per domain. Checkpoint selection uses mean token cross entropy averaged equally over six domains. Historical formation has a separate retention measure because its development heads were available to the preceding adapter. Development prompts are reused across checkpoints. A single-reference exact match can reject a valid paraphrase.

The final comparison uses 64 pictured translations, 48 Chinese reading questions and 48 further character families pictured both with and without the historical passage. These 208 inputs were reserved after training had started, before scoring a final model. Model selection uses development data only. The comparison runs the underlying stock model, the initial EquiSymbol model and the selected checkpoint on identical inputs. The character scoring requires the edition's semantic and phonetic roles and pictured script categories. Missing-passage responses are scored for abstention. Translation uses a character n-gram overlap score, and short reading answers use the supplied alternatives. These measures leave general conversation quality open. [Reserved cohort](../evidence/multimodal/long-vision/reservation.json)

The terminal script reports a paired bootstrap interval for each task and comparator. Eligibility for further review requires at least one strictly positive lower limit against each comparator and a mean decrease no larger than five percentage points on any task. The preview and released chat have separate selectors.

## Workstation commands

From the EquiSymbol checkout, the installed service runs the trainer and then the final comparison. The private run directory is `.local/multimodal/long-vision-v1`.

```bash
systemctl --user status equisymbol-long-vision-v1.service
journalctl --user -fu equisymbol-long-vision-v1.service
tmux select-window -t equisymbol-train:long-vision
```

To reproduce the preparation on another installation with the addressed data, run `python -m research.long_vision_data` and then `python -m research.long_vision_review reserve` with the glyph desk browser available. The latter writes the original image inputs and the reservation. Run `deploy/run-long-vision.sh` with the intended physical GPU index in `EQUISYMBOL_TRAIN_GPU`. The launcher reads the corresponding physical UUID and the trainer holds the shared GPU lock. [Trainer](train_long_vision.py) · [Paired final evaluation](long_vision_review.py)

### Reading an unfamiliar formation clause

On a pictured 休 entry the early checkpoint said the passage was absent. The card visibly reads “息止也。从人依木。” The earlier formation corpus selected particular phonetic compounds and depictions. It contained zero training records headed 休. We used this observation to add original entries with a construction clause beginning 从 or 從 that fell outside those selection patterns. A clause copied from the edition and its head supervise the response. The model receives only the page and question at inference. [Original response and checkpoint](../evidence/multimodal/long-vision/first-visual-miss.json)

The supplement reserves 32 further families in intact and passage-removed pairs, excludes 休 and the terminal comparison families, and adds 305 labelled pages from 254 other families. A portion of the original formation positions changes to these pages after step 2,000. The optimizer moments, broad-task stream and parameter count carry across this change. The paired reading check requires both the correct head and the normalized edition clause on an intact page, or the head and an abstention when the passage is absent. This deliberately strict check may miss a good paraphrase. Results identify performance on the two views separately. [Supplement reservation](../evidence/multimodal/long-vision/edition-clauses.json)

To talk to the most recent saved weights, select **Training preview · latest saved weights**. The web reply includes the SHA-256 digest. The same checkpoint can also write its predicted ink to a PNG from the command line. [Latest checkpoint on lachlanserver](http://127.0.0.1:8182/?model=latest)

```bash
python -m research.chat_long_vision "图上的文字是什么意思？" \
    --image entry.png --checkpoint path/to/model.safetensors --ink reply.png
```

On the first three development science questions the initial model gave three correct letters and the step-2,000 model gave one. Both checkpoints answered all three development chart questions exactly. We therefore reserved an additional 64 science images and 64 chart images to check free answers after the fit. The check removes decoded RGB duplicates of earlier training, validation and test pictures before selecting by hash. Stock, initial and selected weights answer the same 128 prompts. The report uses case- and whitespace-normalized exact responses and paired differences. It runs after the 208-input comparison. Eligibility also requires a decrease of at most five points on each visual task against both comparators. The additional check was designed after the development failures and before access to its model outputs. [Visual retention reservation](../evidence/multimodal/long-vision/retention.json)

On the RTX 4090 D, steps 2,576 through 2,704 took 54.84 seconds for 512 examples and 19,352 supervised answer tokens, or 9.34 examples and 353 answer tokens per second. Prompt and image tokens are additional. The physical board counter advanced by 9.07 kJ during that interval and includes other processes on the board. This window covers training between development evaluations. [Timing and energy counters](../evidence/multimodal/long-vision/throughput.json)

### First checkpoint after adding the formation clauses

At step 3,000 the model had received 12,000 examples and 465,426 supervised answer tokens. Between steps 2,000 and 3,000 it received 250 examples from the new supplement and 3,750 from the other training streams. The comparison measures the joint effect of continued training and the new examples.

| Free answer on the 32 reserved heads | Step 2,000 | Step 3,000 |
|---|---:|---:|
| Names the head on the intact page | 2 | 8 |
| Reproduces the construction clause on the intact page | 3 | 4 |
| Names the head and gives the clause on the intact page | 0 | 2 |
| Names the head and abstains on the page with the passage removed | 0 | 3 |
| Succeeds on both views of the same head | 0 | 1 |

All three paired intervals for complete answers include zero. On the separate 休 example, the same input and question first elicited 息 as the head and later produced “字头是「休」。《说文》原文说「从人依木」。” The response correctly identifies the character and quotes the edition. It leaves the requested modern paraphrase unwritten. [Paired developmental measurements](../evidence/multimodal/long-vision/first-stage-comparison.json) · [Both original replies and the checkpoint digest](../evidence/multimodal/long-vision/checkpoint.json)

[![Actual workstation reply to the pictured 休 entry at update 3,000](../evidence/multimodal/long-vision/pictured-result.png)](http://127.0.0.1:8182/?model=3000)

The 31.9 MB adapter restores the research checkpoint on top of the existing backbone. [Download the checkpoint](../models/vision-chat/controls/long-vision-3000.safetensors) · [Chat with these exact weights on lachlanserver](http://127.0.0.1:8182/?model=3000)
