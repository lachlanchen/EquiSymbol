# What can a frozen language decoder learn through its visual encoder?

Two questions about the same timetable can have different correct answers when the passenger changes their arrival time. The previous table adapter gained six such routes against the stock backbone in a 512-token evaluation, but lost 38 of 120 pictured numeric questions in aggregate. Of its 7,966,385 updated parameters, 6,750,208 were low-rank language projections. We trained a smaller update to test whether adapting the connection between the image and the decoder could preserve arithmetic. [Previous comparison](visual-residual-serving.md)

### Parameters and gradient paths

| Part | Earlier table adapter | Isolated image connection |
|---|---:|---:|
| Visual merger projections | 786,432 | 786,432 |
| Low-rank language projections | 6,750,208 | 0 |
| Wordpiece input projection | 65,536 | 0 |
| Grouped and optical vocabulary correction | 35,889 | 0 |
| Native token-image motor | 328,320 | 328,320 |
| **Total updated** | **7,966,385** | **1,114,752** |

Four rank-32 projections add a learned residual to the visual representation before and during decoding. They start with zero output, so the original visual system defines the starting point. With frozen decoder state function $h=F_0(V_\phi(x),y_{<t})$, the next-token distribution is $\operatorname{softmax}(W_0h)$. The painter predicts a 16-by-32 bitmap from a detached copy of $h$. Its pixel loss gives zero gradient into the visual connection; the token loss gives zero gradient into the painter. A text-only request skips every visual projection, and the painter never alters a word probability. Both tasks use the same forward states. [Model implementation](../radial/vision_bridge.py) · [Gradient isolation test](../tests/test_vision_bridge.py)

Across the four trained projections the update's Frobenius norm was 2.4–6.1% of its frozen base projection. Each update had rank 32; its largest singular direction accounted for 87.9–97.9% of the squared update norm. We computed the singular values from the two thin QR factors. This concentration is measured in weight space. Whether reducing the deployed rank retains free-answer accuracy requires a separate test. [Measured spectra and base norms](../evidence/vision-bridge-v1/merger-norms.json)

The single GPU fit made 512 AdamW updates using 57,128 supervised answer tokens and 2,048 training presentations. Each step included a TabMWP training table with a worked solution, both turns about one MBTA schedule, and a Chinese reading question on a pictured CMRC training passage. The 512 numeric tables and the 512 Chinese passages were distinct within each source. The training loop took 125.5 seconds on one RTX 4090 D and peaked at 7.04 GiB allocated. The checkpoint occupies 4,460,352 bytes; inference loads a 2,128,646,784-parameter system. The 7.15-fold saving counts updated parameters. The change to the entire model's parameter count is 0.32%. [Data and exclusions](../evidence/vision-bridge-v1/data.json) · [Fit ledger](../evidence/vision-bridge-v1/fit.json)

The fresh test used 96 further numeric tables from the official TabMWP test sample, 32 further pictured Chinese XQuAD passages, and new timetables on 31 previously excluded MBTA routes. The 155 trips used in these new tables did not occur in the prior test; one route lacked a second eligible five-trip window. The backbone's exposure to public benchmarks during pretraining is unknown. The numeric score requires a natural stop and the correct last number. Both timetable turns require a natural stop and exactly the two expected distinct times, in order. All three systems received the same image and question; the follow-up included each system's own first reply. The weights and supervision both changed relative to the previous adapter. [Prospective protocol](../evidence/vision-bridge-v1/protocol.md)

### Run the fitted model

From a checkout with the local Qwen3-VL-2B-Instruct base installed, the ordinary CLI accepts an arbitrary question and an optional original image. It writes the raw predicted token shapes and returns every generated token ID, the readable reply and its stop.

```sh
python -m research.chat_long_vision 'What does the table show?' \
  --architecture bridge --device cuda --image table.png --limit 512 --ink predicted.png
```

[Download the trained update](../models/vision-chat/controls/vision-bridge.safetensors) · [Local setup and checkpoint requirements](vision-chat.md)

### Held results at full answer length

| Correct answers | Stock Qwen | Previous table adapter | Isolated image connection |
|---|---:|---:|---:|
| Numeric answer on a new table | 88/96 | 62/96 | 80/96 |
| Exact span on a new Chinese passage | 10/32 | 15/32 | 16/32 |
| Both turns on a new timetable | 0/31 | 2/31 | 13/31 |

The smaller update gained 22 numeric answers and lost four against the previous adapter, a net improvement of 18.8 percentage points (paired 95% interval +9.4 to +28.1). On the new timetables it gained 11 complete conversations and lost none. Against stock it missed eight numeric answers that stock got right. The difference was −8.3 points (interval −14.6 to −3.1); the lower limit missed the ten-point retention margin. The existing web chat therefore retained its checkpoint under this trial's decision rule. The public CLI exposes the trained weights for direct inspection. The original sources and token IDs reproduced all 570 scored responses across the three models. [Paired results](../evidence/vision-bridge-v1/result.json) · [Independent recount](../evidence/vision-bridge-v1/audit.json)

On a price comparison between an ice-cream truck and a funnel-cake stand (TabMWP 23953), the previous adapter answered 1,154. The new model worked through the difference and answered 154, matching the table. In Chinese reading, a drought question asked how many regions were affected. The new model answered that the plants all died; the previous model returned the requested quantity. [First gains and losses in registered source order, with original replies and pictures](../evidence/vision-bridge-v1/examples.json)

For the first 16 pictured passages we compared both painters on the same hidden states and 151 visible generated token positions. Mean glyph foreground overlap per passage changed from 0.420 to 0.422 (paired difference interval −0.003 to +0.007). A fresh CLI call on the first picture reproduced all tokens in the batch reply. It wrote the battle name with a middle dot where the edition used a bullet, which the exact-span scorer marks as a miss. [Original pictured question](../evidence/vision-bridge-v1/demo/input.png) · [Actual predicted glyphs](../evidence/vision-bridge-v1/demo/output.png) · [Token IDs and reference](../evidence/vision-bridge-v1/demo/reply.json) · [Motor measurements](../evidence/vision-bridge-v1/ink.json)

### Half-strength visual correction

The next comparison used one fixed coefficient of 0.5 on the four fitted visual corrections. Every page receives the same coefficient. Inference restores the same 4.46 MB checkpoint and halves its four up-projection matrices in memory. The nonlinear decoder means that halving the update does not imply halfway accuracy. We tested another 160 pictured numeric tables, 32 pictured Chinese passages and two questions on each of 28 disjoint five-trip windows. Four of the original routes had no further eligible window. The panel reused the source collections and its sources were held out of these updates. [Registered comparison](../evidence/vision-bridge-midpoint-v1/protocol.md)

| Correct responses | Stock Qwen | Previous table adapter | Full bridge | Half bridge |
|---|---:|---:|---:|---:|
| Numeric table | 135/160 | 106/160 | 124/160 | 134/160 |
| Pictured Chinese passage | 11/32 | 17/32 | 14/32 | 13/32 |
| Both timetable answers | 0/28 | 1/28 | 15/28 | 0/28 |

Against stock the midpoint gained 3 numeric answers and lost 4. Its paired 95% difference interval was -3.8 to +2.5 percentage points. The midpoint missed the registered joint criterion. [All counts and paired intervals](../evidence/vision-bridge-midpoint-v1/result.json) · [Token-level and source recount](../evidence/vision-bridge-midpoint-v1/audit.json)

A secondary scoring check allowed extra times in explanations and credited the final departure–arrival pair when both replies stopped naturally. In model order (stock, previous, full bridge, half bridge) the counts were 0, 4, 16, 0 of 28. The recount independently verified 992 responses, 140 source trips and 9 paired intervals. [Timetable scoring sensitivity](../evidence/vision-bridge-midpoint-v1/answer-format.json) · [First discrepancies and original pictures](../evidence/vision-bridge-midpoint-v1/examples.json)

The CLI option `--architecture bridge-midpoint` restores this configuration. [First reserved numeric question](../evidence/vision-bridge-midpoint-v1/demo/input.png) · [Fresh CLI reply and token IDs](../evidence/vision-bridge-midpoint-v1/demo/reply.json) · [Native predicted ink](../evidence/vision-bridge-midpoint-v1/demo/output.png)

### Choosing the visual weight from the page

A small classifier learns from cases where changing the strength changes whether the answer is correct. Each of 192 additional training images received both settings, with greedy free generation in each condition. On 28 images only full strength answered correctly and on 13 only half strength did. The remaining 151 gave the classifier no target. Fitting a balanced logistic regression used the 41 disagreements and one contrast-and-margin variant per image. The 626 coefficients including the intercept read local ink density, horizontal and vertical profiles, and the ink bounding box aspect ratio. The classifier has no access to a prompt, answer, source ID, or dataset label at inference. The four rank-32 connections share its decision. Text-only requests retain the original decoder. [Protocol](../evidence/learned-visual-strength-v1/protocol.md) · [All calibration outcomes](../evidence/learned-visual-strength-v1/fit.json)

For picture features $x$, the fitted decision is $a(x)=1$ if $w^Tx+b>0$, and $a(x)=1/2$ otherwise. Each image projection becomes $Wh+a(x)UDh$. This changes only the additive correction; both settings use identical language and vision backbone weights. For a request containing several pictures the gate averages their layout features. The measured panels contain one picture per conversation.

The calibration signal was concentrated by document type. On maths, full strength alone succeeded on two tables and half strength alone on 13. The four informative Chinese passages and all 22 informative timetables favoured full strength. A format-sensitive classifier can therefore improve scores even without learning which individual arithmetic operations are difficult.

| New pictures | Stock Qwen | Previous table adapter | Full strength | Half strength | Learned strength |
|---|---:|---:|---:|---:|---:|
| Numeric tables (/160) | 142 | 93 | 128 | 141 | 141 |
| Pictured CMRC passages (/64) | 29 | 47 | 45 | 40 | 45 |
| Timetables, both turns (/28) | 0 | 1 | 10 | 0 | 10 |
| Pictured XQuAD passages (/8) | 4 | 5 | 5 | 4 | 5 |

Numeric tables come from TabMWP’s official test sample. The 64 CMRC development passages exclude every normalized official training passage; prior project evaluation exposure is unknown. The 28 timetable pictures have 140 trips absent from all earlier panels; their route IDs were excluded from training. Questions use the same boarding-margin pattern as training. The eight remaining XQuAD passages provide a descriptive check. The five models received identical batches within each comparison, with up to 512 generated tokens on tables and timetables and 64 on pictured passages. Every follow-up used the model’s actual first reply. [Source roster](../evidence/learned-visual-strength-v1/sources.json) · [Full outputs and decoding times](../evidence/learned-visual-strength-v1/held-freeze.json)

| Learned strength minus control | Gains | Losses | Difference, percentage points (paired 95% interval) |
|---|---:|---:|---:|
| Numeric tables vs Previous table adapter | 56 | 8 | +30.0 (+21.2, +38.8) |
| Numeric tables vs Stock Qwen | 7 | 8 | -0.6 (-5.6, +4.4) |
| Timetables, both turns vs Stock Qwen | 10 | 0 | +35.7 (+17.9, +53.6) |
| Timetables, both turns vs Full strength | 0 | 0 | +0.0 (+0.0, +0.0) |
| Pictured CMRC passages vs Full strength | 0 | 0 | +0.0 (+0.0, +0.0) |

The learned decision met the five registered comparison criteria. The margins for retaining accuracy were ten percentage points. These bootstrap intervals describe variation across the sampled cases in the given document formats. The study did not test photographed material, unfamiliar timetable designs or the pretrained backbone’s prior exposure. [Counts, intervals and per-case outcomes](../evidence/learned-visual-strength-v1/result.json)

The classifier chose full strength on 14/160 numeric tables, 64/64 pictured cmrc passages, 28/28 timetables, both turns, 7/8 pictured xquad passages. Altering margin and contrast changed 5 of 260 decisions. This tests the decision alone. The original pictures supplied all reported answers.

On one CPU core, five passes over 260 already-decoded images had a median decision cost of 1.09 ms per image. The serialized decision weighs 16,207 bytes. On all 260 held episodes the selected fixed-strength model and the adaptive model returned identical token IDs, text and stops. The independent audit decoded and scored 480 calibration and 1,440 held replies against the original references. [Token, timing and interval recount](../evidence/learned-visual-strength-v1/audit.json)

Each timed held pass included one model restore, the text-only probe and 288 free replies on one card. Stock Qwen used 298.3 seconds for 61,018 emitted tokens; the adaptive model used 170.1 seconds for 29,994. These are observed single sequential passes, sensitive to output length and batching.

Run the trained model on an image with the ordinary inference command.

```bash
python -m research.chat_long_vision "Read this table and explain your answer." \
  --image table.png --architecture bridge-adaptive --device cuda \
  --limit 512 --ink predicted-ink.png
```

[First held numeric image](../evidence/learned-visual-strength-v1/demo/input.png) · [Original singleton reply and stop](../evidence/learned-visual-strength-v1/demo/reply.json) · [Actual predicted ink](../evidence/learned-visual-strength-v1/demo/bridge-adaptive.png)

The first entry in the earlier character-formation panel was 遞. Its specialist recovered 辵 as semantic and 虒 as phonetic and identified seal script. The same user question and the original complete and stripped pictures were also given to the document reader, with a 96-token limit. The document reader called 鹿 the form component on the complete picture and introduced 又 when the dictionary clause was removed. Both replies reached the 96-token limit. The specialist had explicitly acknowledged the missing clause. This is a previously published example outside the new scores. [Both raw answers, pixel digests and stops](../evidence/learned-visual-strength-v1/character/result.json)

In the browser, the first reserved numerical table asked for the price difference between two signed items. The model read 6,047 and 2,896 and gave 3,151. On the first reserved timetable, route 101, it picked departures at 21:30 and 22:25. The first eligible departures were 21:00 and 22:00. Both runs used the same model. The timetable follow-up included the first reply and the original picture. [Numerical screenshot](../evidence/learned-visual-strength-v1/desk/arithmetic.png) · [Timetable screenshot](../evidence/learned-visual-strength-v1/desk/conversation.png) · [Timetable answers and references](../evidence/learned-visual-strength-v1/desk/result.json)
