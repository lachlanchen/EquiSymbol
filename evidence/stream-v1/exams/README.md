# What the compact language model reads and writes

The [79.52M assistant](../assistant/) answered **233/512 English** and
**108/512 Chinese** short questions on new MLQA pairs. Supplying a different
article of similar length reduced these counts to **2 and 0**. The reader
uses the passage. It often chooses the wrong part. Among 256 articles per
language, it answered both questions correctly on just **52 English and
8 Chinese** articles. We kept its ordinary decoder.

These measurements concern the bilingual model after instruction training.
No page lookup, historical archive, visual adapter, teacher or code execution
contributed at inference. All requests are typed. The tests measure the
language component of the visual reader. They provide no estimate of
recognition accuracy for photographs.

## Free generation

The [open response protocol](open.md) sets the answer budget and the
rules for a valid stop. Reading exact match uses the publisher's MLQA
normalization with a nonempty answer. F1 also requires a valid stop.
The models saw related tasks in training, and several panels were used
in previous work. The [MLQA selection](replies.json) checks for overlap
with earlier panels. It cannot rule out every pretraining exposure.

| Source | English exact | F1 | Chinese exact | F1 |
|---|---:|---:|---:|---:|
| MLQA, two questions per article | 233/512 | .596 | 108/512 | .434 |
| MLQA, exchanged paragraph | 2/512 | .019 | 0/512 | .045 |
| XQuAD | 595/1,190 | .616 | 402/1,190 | .509 |
| Earlier [grounded comparison](../../native-grounded-v1/reading/) | 33/64 | .613 | 26/64 | .611 |
| Earlier paired reading | 38/64 | .656 | 28/64 | .626 |

On MLQA, intact minus exchanged exact match was **45.1 percentage points**
in English (95% paired article interval 41.0 to 49.4) and **21.1** in Chinese
(17.8 to 24.4). All these native requests fit. The passage contained the
reply in 466 and 446 intact cases, respectively. A substring alone is weak
evidence of understanding. In the earlier grounded comparison, the
[previous checkpoint](../../native-grounded-v1/reading/result.json)
got 14 and 7 correct. That comparison is descriptive. The tests are reused,
the model and training data changed, and 54 of its Chinese questions
concerned legal cases.

**Does learning an extra source address help?** The alternative
decoder answered both questions on 54 and 10 articles. Each language gained
two pairs without a loss (+0.78 points, 95% interval 0 to 1.95). Both
intervals touch zero. The two required positive lower bounds were missed.

| Other tasks | English | Chinese |
|---|---:|---:|
| Arithmetic with reserved operands, exact | 327/640 | 346/640 |
| MGSM, exact final number | 8/250 | 2/250 |
| OPUS, mean sentence character F-score | .579 | .307 |
| OPUS, next target instead | .162 | .013 |
| FLORES, mean sentence character F-score | .514 | .202 |
| FLORES, next target instead | .207 | .020 |

Only one MGSM problem had the right final number in both languages. The
arithmetic results do not support relying on this model for calculations.
Translation uses the output language as the column and 64 pairs per source.
The [score](../../../research/native_transfer.py) measures character overlap.
It can credit a fluent mistranslation and gives no assurance of factual fidelity.

## The difference between choosing text and writing its label

We scored every proposed continuation without a chat frame, using
negative log probability per character except on BoolQ, where the sum
decides. The table gives **counts**. The last three columns instead ask
the native assistant to emit a single capital letter, first in the original
order, then with a cyclic shift of one. “Both” requires the right content
under both labels.

| Collection | N | Uniform | Corpus | Assistant | MiniMind 3 | Letter | Shifted | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ARC-Challenge | 1,172 | 25.0% | 292 | 264 | 269 | 304 | 284 | 40 |
| ARC-Easy | 2,376 | 25.0% | 957 | 970 | 674 | 641 | 594 | 130 |
| HellaSwag | 10,042 | 25.0% | 3,039 | 3,000 | 2,794 | 2,623 | 2,490 | 302 |
| BoolQ | 3,270 | 50.0% | 1,676 | 1,787 | 1,357 | 1,761 | 1,200 | 12 |
| C3-M | 1,991 | 27.8% | 866 | 895 | 839 | 656 | 729 | 181 |
| C3-D | 1,825 | 26.4% | 706 | 767 | 621 | 650 | 627 | 235 |

The unweighted mean of the six continuation rates was 38.15% for the
corpus model, 39.14% for the assistant and 32.80% for MiniMind.
ARC-Challenge fell below uniform guessing. Of 20,218 requests with
a valid letter in both orders, the assistant changed its chosen content
**17,618** times. Across all 20,676 questions, only **900** had both
answers correct. A valid output code need not identify a stable concept.

We used the [63.91M MiniMind 3 SFT checkpoint](choices.md) with its
own tokenizer and chat format. Only 654 original-order outputs were
valid letters. It ran out of space on 19,947 of 20,676 under the same
eight-token budget. In free reading it scored zero exact on MLQA and XQuAD.
On intact MLQA its text F1 including capped content was .077 and .090,
and 24 English prompts lost part of their context. Many outputs violate
the short-answer format. The two checkpoints differ in scale, training,
tokenization and possible benchmark exposure. The chat comparison
confounds compliance with knowledge. A [separate comparison](cycles/plan.md)
scores legal answer strings for both models in every cyclic order.

## Evidence and cost

* [Choice protocol and sources](choices.md), [requests](options.json),
  [sealed outputs](options/freeze.json), [counts, truncation and intervals](options/result.json).
* [Free generation](open.md), [requests](replies.json), [sealed outputs](replies/freeze.json),
  [all conditions, stops, ablations and intervals](replies/result.json).
* [Recount implementation](../../../research/verify_stream_exams.py)
  and [receipt](verification.json). The recount checks 226,065 continuation
  costs, 144,732 letter responses, 36,160 open replies and 557 paired
  intervals from the frozen records. It does not run inference again.
  The first recount stopped on a division label containing a slash.
  Parsing the label by field fixed the recount without changing the
  original generations or scores.

The two complete FP32 collections took 620.5 and 510.0 seconds on one
RTX 4090 D, including the extra comparisons. A one-core verification took
202.4 seconds. Source materials and individual responses stay private.
