# Which marks answer the question?

[Decision and endpoints](protocol.md) · [Writing by runs](../phrase-ink/)

The reader sees the photographed question and passage, or their typed or saved equivalents. It may finish before writing anything. Otherwise it writes one to sixteen marks at a time, up to 128 in all. This test asks how an independently trained reading update and the requirement of a literal source change both answers and refusals.

## Fixed input and output

Use the earlier register of 8,286 visual addresses. Compress a stream by looking up these marks and preserving all complete ordinary merges with the same visible cells. Encode intervening gaps from left to right, taking the longest matching run up to length sixteen. Require exact reassembly. A missing cell in the reading plane has the same context representation as a question mark. Retain its picture in the paired stream and make this location a barrier to quoted text. A real question mark remains quotable.

The checkpoint uses its existing user and assistant boundaries. The body of the user turn is

```text
Answer the question with the shortest exact quote from the passage in its original language. If the passage does not answer the question, return an empty reply. Do not explain.

Passage:
[observed passage]

Question:
[observed question]
```

Only control line breaks and the outer boundaries supply special actions. The material in brackets is replaced by glyph runs. There is no answer-language label or per-source switch. Allow 1,536 positions including a reserve of 128 writer actions. Count unavailable inputs and overlength cases as failures. Never truncate a passage to reach this budget.

At each step compare the logits in address order, keeping the first maximum. Free writing permits any addressed run that fits and stop. Page writing permits stop plus all fitting runs preserving at least one contiguous match for the entire reply. Multiple positions with identical spelling contribute one action, since every feasible interval is retained. The resulting probability is conditional on this choice set at that step. A high conditional probability says little about whether the question is answerable. Return the original and proposed ink of the first matching interval separately from the newly written ink. A repeated spelling carries the count of alternatives. Refusals have neither ink nor a location.

## Training

Use the English SQuAD 2.0 training split and its aligned Chinese translation, DuReader Checklist training, and CMRC 2018 training. Use the recorded original language and question addresses. A fifth group asks the aligned Chinese question about its English training paragraph and keeps the English answer, with the same impossible flag. No invented labels or answer alternatives. Reject misalignments, empty fields and pairs above 960 combined source marks. Use the first accepted 1–96 mark target that literally occurs and is fully representable by this writer. Negatives receive the end action only.

Before any fit, exclude a matching article title, passage, question or 47 consecutive normalized letters or numbers shared with the earlier relevant development inputs. Apply the overlap check to input surfaces without using evaluation answers. Include both XQuAD scripts, the earlier Traditional Chinese conversions and the museum panels. This is an exclusion on the reading course. The base network and the camera have different histories.

Keep original title groups together. Withhold the existing article hash partition for a loss check only. In each training stratum take eligible rows in ascending SHA-256 rank, counting each input only once. Use up to 12,288 positive and 6,144 negative cases from each of the first three sources, 6,144 positives from CMRC and 8,192 positives and 3,072 negatives from the cross-language source. Calibration uses up to 128 of each available sign per source with no repeated input surface or 47-character match to training. Count every retained line once. Preserve the private index and compressed trajectories.

Initialize from Qwen3-4B-Instruct-2507 at the revision recorded in [the bank](../phrase-ink/bank.json). Reuse its projected weights and initialize a new rank-eight query and value update in the upper eighteen layers, independent of the translation update. Use the previous causal cross-entropy recipe for one complete pass including stop, with AdamW at peak 0.00006 and gradient norm clipping at one. Set 2,048 padded positions per group. If the capacity check fails, try 1,536, then 1,152 if all sequences fit. Reset every check update. Verify the initial and final parameter digests. Save only the planned terminal update. Calibration scores do not select a threshold or checkpoint.

## Reading and scoring

Run the original and adapted body in both writing modes, on identical paired inputs, with a common batch partition. Compare replies with their saved pictures, action boundaries, all possible page offsets and cited source pixels before opening the evaluation answers. Score the trained page writer even if another method performs better. The reference decision and intervals are fixed in the [primary plan](protocol.md). Use both the visible answer under the previous support check and the former forced quote as controls. Exact means the previous normalized answer score with a natural, nonempty stop on a positive. A successful refusal is exactly one end action on a negative. A wrong museum page is an intervention on the source. Report response frequency there without asserting that a new page can never also contain an answer.

These results compare systems on previously seen material. Keep raw pages, references, outputs and model updates local. The numerical result and the application replay have separate receipts.
