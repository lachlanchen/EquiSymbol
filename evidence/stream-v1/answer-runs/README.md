# Learning when to quote a page

**Training made a larger difference than enforcing a quotation.** On pictures of 256 typeset English questions and passages, exact answers rose from 96 to 216 with the reading update and a common page restriction. On 256 Simplified Chinese questions they rose from 58 to 173. The trained writer answered 61 of 96 Chinese questions on English pages with the correct English phrase. It remains an optional workstation reader.

[Local reader and writer](../../../docs/read-write.md) · [Plan](protocol.md) · [Inputs and learning](training.md) · [Proof](geometry.md) · [Scores](score.json) · [Recount](audit.json) · [Application](browser.json)

## The same body reads and translates

The reader uses the [visual front end](../coherent-reading/) and [writing layer](../phrase-ink/) of the bilingual system. A new set of weights changes where the network looks. It learns to read a passage with a question and to end immediately on an unsupported question. The terminal update is the one evaluated. The translator keeps its previous update. Both use the same pretrained [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) body with a projected inventory of runs of visible marks.

Each new run consumes one network decision. Free writing can draw any of the registered runs that fit. Page writing permits only runs that preserve a contiguous match to the camera’s reading of the passage. Both allow a stop, including an immediate refusal. Each run is recoverable from its saved mark images and length. The application retains **every possible matching interval**. It downloads the first original occurrence and the proposed reading together. The new answer has a separate stream.

## Learning and resources

The [training course](course.json) contained 39,983 positives and 16,765 negatives, drawn from real English and Chinese SQuAD 2.0, DuReader Checklist and CMRC 2018 training examples, including pairs of Chinese questions with the aligned English passages. We excluded evaluation titles, field matches and shared normalized spans of 47 characters, as specified in the plan. The [fit](fit.json) made 7,274 updates in 1,652 seconds on one RTX 4090 D. It adjusted 1,474,560 weights in a network with 3,946,300,416 active base parameters. This is a small update to a large model. The full fit including calibration used 0.141 kWh of board energy and 11.82 GiB peak allocated device memory. Under supplied histories, mean loss per action on 1,135 held calibration inputs fell from 3.318 to 0.235 nats.

## Questions with and without answers

Each cell gives **exact answers out of 128 / correct refusals out of 128**. Small is the earlier span reader. Checked applies its support decision. Free and Page keep the original 4B weights. The last two columns add the reading update.

| Questions | Total | Small | Checked | Free | Page | Fitted free | Fitted page |
|---|---:|---:|---:|---:|---:|---:|---:|
| SQuAD 2.0 | 256 | 97 / 0 | 88 / 95 | 33 / 11 | 34 / 26 | 102 / 108 | 102 / 108 |
| SQuAD, Chinese | 256 | 48 / 0 | 44 / 75 | 15 / 9 | 16 / 21 | 65 / 104 | 66 / 104 |
| DuReader | 256 | 19 / 0 | 19 / 52 | 28 / 32 | 29 / 53 | 28 / 118 | 28 / 118 |

Balanced scores average the two proportions. The three differences compare the fitted page writer with each control. Units are percentage points. Brackets give 95% percentile intervals from 10,000 paired draws of source groups.

| Set | Groups | Score (%) | Minus Checked | Minus Page | Minus Fitted free |
|---|---:|---:|---:|---:|---:|
| SQuAD 2.0 | 35 | 82.0 [77.1, 86.7] | 10.5 [2.3, 19.2] | 58.6 [52.4, 64.4] | 0.0 [0.0, 0.0] |
| SQuAD, Chinese | 35 | 66.4 [61.2, 71.5] | 19.9 [14.2, 26.0] | 52.0 [46.1, 57.5] | 0.4 [0.0, 1.2] |
| DuReader | 256 | 57.0 [52.8, 61.4] | 29.3 [23.1, 35.4] | 25.0 [18.5, 31.6] | 0.0 [0.0, 0.0] |

Learning passed the prespecified comparison with the original body. Restricting fitted writing to quotations did not improve the balanced score reliably over free writing. The comparison with Checked improves on all three sets, but the decision also requires at least half the answerable questions correct on each. **DuReader fails that requirement.** The model declined 43 answerable questions, one other response ran out of space, and 56 visible answers were wrong. An exact reference was present in the proposed page for 117 positives. Just 28 of those were found. The fitted model gained 18 and lost 19 exact answers relative to the original constrained writer. Its balanced advantage on this collection comes from withholding more unsupported answers.

## Questions with an intended answer

Every cell gives exact answers on the **full** set. Refusals, unfinished writing and unavailable inputs count as misses. The last row asks in Chinese about English [XQuAD](https://github.com/google-deepmind/xquad) passages and checks the English answer. [Earlier cross-language results](../reading-order/) required a Chinese answer, a different test.

| Questions | Total | Small | Checked | Free | Page | Fitted free | Fitted page |
|---|---:|---:|---:|---:|---:|---:|---:|
| English | 256 | 204 | 177 | 93 | 96 | 217 | 216 |
| Simplified Chinese | 256 | 162 | 161 | 57 | 58 | 173 | 173 |
| Traditional Chinese | 246 | 134 | 130 | 40 | 41 | 106 | 109 |
| Tilted English | 96 | 78 | 67 | 26 | 26 | 80 | 80 |
| Tilted Chinese | 96 | 62 | 60 | 23 | 24 | 65 | 65 |
| Museum pages | 48 | 38 | 35 | 16 | 16 | 40 | 39 |
| Chinese on English | 96 | — | — | 24 | 27 | 61 | 61 |

Replacing a museum screenshot with another led to 47 refusals and one reply. None matched the original answer. On the intact pages, both questions were right in 16 of 24 pairs. On English XQuAD pages that count rose from 4 to 20 of 48 pairs after training. Relative to the small reader, the fitted writer gains 12 upright English and 11 upright Chinese answers. Both matched intervals include zero. It loses **25** Traditional Chinese answers, with a paired difference of −10.2 points [−18.7, −1.6]. An exact reference string was present in the original writing alphabet for only 153 of 246 cases. All 246 encountered at least one unaddressed reading in the page or question. Some camera packets also changed relative to Small. For instance none of the 246 original Traditional Chinese page packets matched byte for byte. The comparison of the four writing conditions holds input fixed.

## What the answer can prove

The location check reopened 5,632 distinct paired streams. It accounted for all 7,640 generations. The first divergence between free and page writing occurred on 597 of 1,910 prompts before training and 93 after it. All 513 immediate free refusals remained refusals. The page writer declined twice more. Of the remaining 1,395 responses with ink, 1,394 completed and one reached the limit. In 240 cases more than one matching interval survived. The restriction supplies evidence for spelling and location even when it makes no difference to accuracy. A second calculation verified 64 intervals from the stored replies.

[All four generations](outputs.json) · [Original intervals and pictures](verification.json) · [Application plan](application.md)

These are repeated development comparisons. Some input pictures were derived from typeset text. Earlier exposure during general pretraining is unknown. No benchmark image, question or model reply is included in the public demonstration. The desktop and phone examples below use material written for testing.

## Read the answer again

[![A pictured paragraph in English, a Chinese question and the source of the English reply](examples/desktop-cross.png)](examples/desktop-cross.png)

The [original English picture](examples/desktop-cross-source.png) gave **Green Street Library** to a [question in Chinese](examples/desktop-cross-question.png). Compare the [letters as photographed](examples/desktop-cross-citation.png) with the [written answer](examples/desktop-cross-answer.png). The two layers are available as [a quotation](examples/desktop-cross-citation.eqr) and [an answer](examples/desktop-cross-answer.eqr). The [trace](examples/desktop-cross.json) records the choice at each step. A second question on that page gave **City Museum**. Moving Tuesday's meeting to Thursday while keeping the Tuesday question triggered [an immediate refusal](examples/desktop-changed.png). Asking the same Chinese question after the model translated the picture gave [格林街图书馆](examples/desktop-translated.png).

Desktop and phone layouts each exercised 24 paths, including two uses of the reply, a damaged file, a drawing outside the table, a change of task and two matching locations. The browser made no remote requests. It reproduced both inputs, answer pixels, stop, writing decisions and source location on the first four original cases from each of 15 strata. All 60 matched. The initial model load in that process took 28.3 seconds. The [command-line check](cli/replay.json) read [a different notice](cli/input.png), returned [Room 607](cli/answer.png), reopened the [paired answer](cli/answer.eqr) in a second process and recovered all eight cells.
