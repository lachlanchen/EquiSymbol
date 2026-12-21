# Does learning to predict written marks improve reading?

[Original design](protocol.md) · [What the geometry implies](geometry.md) · [Answer scores](result.json) · [Independent recount](recount.json) · [Use the shared reader](../shared-reader/)

Training with printed questions improved the reader on photographs. With the question also shown in print, Ink earned 77.52% credit, 2.40 percentage points above Original (95% interval 1.67 to 3.15). The most informative comparison changes just one thing. Assign each word a random path through the same groups and the reader still earns 77.42%. The difference of 0.10 points has limits of −0.08 to 0.28. Answer reached 77.38%. We found no clear extra benefit from the true shape groups on this test.

Typed questions give a warning. Ink trails Original there by 1.02 points, and the lower limit falls below the prespecified allowance of −1 point. The three updates remain available for comparison. The general reader keeps the original weights.

## Ask about a photograph

Start with a checkout of this revision and the [verified visual backbone](../sightline/#run-locally). The new modules run on the same GPU as the backbone. Replace `notice.png` and the question, and use a new output directory for each trial.

```sh
python -m equisymbol.sightline_model --arm ink --photo --sight --phrase \
  --page notice.png --text 'When does the library close?' --limit 32 --out reading-ink
```

The photograph and the printed question reach the model as two images. Omit `--sight` for the typed route. Change `--arm` to `answer`, `shuffle` or `original` to compare. The default is `original`. Single requests can differ from batched research runs. The model can misread a number or give an answer that the photo does not support.

## Reading unfamiliar photographs

We used all 5,000 [TextVQA](https://arxiv.org/abs/1904.08920) validation questions on 3,166 distinct images. Original is [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b). Answer learns from reference answers. Ink also predicts how a reader of ordinary type distributes its next action over groups sharing the same initial marks. Shuffle uses that same objective with the visible paths randomly reassigned once. Ink against Shuffle tests whether the correspondence to real strokes matters.

Every input requested one word or phrase. Each system generated up to 32 actions with no answer choices or reference length. Credit is mean agreement with the ten human answers, in per cent. We count zero for an empty, incomplete or unreadable answer. Full counts perfect scores and usable counts nonempty decodable replies with a stop. MMF reports the less restrictive [original evaluation](https://github.com/facebookresearch/mmf/blob/8dbafaeadd60d66867d682752e005eb3daf3bf61/mmf/utils/m4c_evaluators.py). Actions include stopping decisions.

Model | Question | Credit | Full | Usable | MMF | Actions | Stops
---|---|---:|---:|---:|---:|---:|---
Original | Printed | 75.12 | 3317 | 4953 | 75.12 | 23439 | cap 47, close 4953
Original | Typed | 83.40 | 3747 | 4995 | 83.40 | 19665 | cap 5, close 4994, stop 1
Answer | Printed | 77.38 | 3444 | 4998 | 77.38 | 20411 | cap 2, close 4998
Answer | Typed | 82.17 | 3692 | 4998 | 82.17 | 18631 | cap 2, close 4998
Shuffle | Printed | 77.42 | 3444 | 4998 | 77.42 | 20566 | cap 2, close 4998
Shuffle | Typed | 82.38 | 3713 | 4998 | 82.38 | 18801 | cap 2, close 4998
Ink | Printed | 77.52 | 3448 | 4998 | 77.52 | 20537 | cap 2, close 4998
Ink | Typed | 82.38 | 3707 | 4998 | 82.38 | 18785 | cap 2, close 4998

Differences are in percentage points. Each interval uses 10,000 paired resamples of whole photographs. Wins and losses count questions. The same views, requested spelling and normalisation apply to every model.

Comparison | Question | Change | 95% limits | Won | Tied | Lost
---|---|---:|---:|---:|---:|---:
Ink − Original | Printed | +2.40 | +1.67 to +3.15 | 359 | 4430 | 211
Ink − Original | Typed | -1.02 | -1.61 to -0.43 | 175 | 4576 | 249
Ink − Answer | Printed | +0.14 | -0.12 to +0.41 | 40 | 4928 | 32
Ink − Answer | Typed | +0.21 | -0.03 to +0.45 | 41 | 4932 | 27
Ink − Shuffle | Printed | +0.10 | -0.08 to +0.28 | 20 | 4968 | 12
Ink − Shuffle | Typed | +0.00 | -0.16 to +0.16 | 19 | 4964 | 17

**Why ties use tenths.** With ten votes and $h$ matches, the credit is $\min(3h,10)/10$. The first count compared the [MMF floating-point results](mmf-order.json) directly. Adding the same ten fractions in different orders can give 0.9 and 0.8999999999999998. The independent integer count stopped at that discrepancy. Across 16 contrasts, [counting in tenths](../../../research/ink_prediction/tenths.py) restored 46 ties in 14 contrasts. These are comparison events and may concern the same question. For Ink against Original in print, four apparent losses became ties. Every mean and interval endpoint changed by less than $10^{-13}$ and every decision stayed the same. The original replies and MMF results remain fixed.

Exact image and question screening against the [adaptation set](sources.json) removed no questions. Exposure during pretraining is unknown. The intervals condition on one fitted model of each kind. They leave out variation from changing the seed, examples or order of training.

## What else can the reader still do?

On the earlier, reused [panel](../visual-dialogue/panel.json), we tested 3,271 presentations for each model. Here each question is printed. Passage and book counts require **both** short answers to be correct. Chart and science counts require exact answers. Translation columns use character F scores, with the family as the unit of averaging.

Model | Passages of 256 | Books of 64 | Charts of 24 | Science of 24 | English to Chinese | Chinese to English
---|---:|---:|---:|---:|---:|---:
Original | 23 | 25 | 10 | 23 | 0.3837 | 0.5191
Answer | 102 | 45 | 18 | 22 | 0.3722 | 0.4763
Shuffle | 101 | 45 | 18 | 23 | 0.3834 | 0.4847
Ink | 100 | 45 | 18 | 22 | 0.3849 | 0.4790

Ink gained 82 passage pairs and lost five relative to Original. It gained 21 book pairs and lost one. When we replaced the page, it answered both questions correctly on zero pairs in either collection. These results establish dependence on the supplied page here. The 45 book successes include all eight affix pairs and just one of eight Hanziyuan pairs. For Chinese to English translation Ink lost 0.0401 against Original (95% limits −0.0566 to −0.0239).

For context, the [earlier 2B experiment](../visual-dialogue/result.json) used different weights and rank. The rows below concern the same printed requests. They cannot isolate the effect of model size.

Earlier model | Passages | Books | Charts | Science | English to Chinese | Chinese to English
---|---:|---:|---:|---:|---:|---:
2B original | 0 | 0 | 0 | 5 | 0.1787 | 0.4331
2B answer | 75 | 39 | 18 | 20 | 0.3281 | 0.4002
2B predictive | 77 | 39 | 18 | 20 | 0.3306 | 0.4064

## What was learned?

Each update trains 12,124,160 parameters in the last ten blocks of a frozen 8,767,123,696-parameter network. Each saw the same 32,768 requests once, including 16,384 translations, 8,192 passage questions, 3,072 book questions, 1,536 charts, 1,536 dialogues, 1,024 questions on word formation and 1,024 on science. The 2,048 optimizer steps contained 589,192 target decisions. One [shared prefix calculation](prefix.json) used 3915.4 seconds of wall time and 1107.7 kJ at the GPU board. It stored 121,071,476,552 bytes privately. None of that cache is required to serve a reply.

Fit | Learning s | Run s | Board kJ | Every action correct of 2,048 | Receipt
---|---:|---:|---:|---:|---
[Answer](../../../models/glyph-stream/ink-prediction/answer.safetensors) | 1516.8 | 1554.8 | 426.8 | 592 | [Training record](fit-answer.json)
[Shuffle](../../../models/glyph-stream/ink-prediction/shuffle.safetensors) | 1605.6 | 1649.0 | 452.7 | 602 | [Training record](fit-shuffle.json)
[Ink](../../../models/glyph-stream/ink-prediction/ink.safetensors) | 1597.7 | 1656.0 | 452.4 | 598 | [Training record](fit-ink.json)

The last count uses a [separate check](rivals.json) with previous actions supplied on training requests. Original scored 296. A [numerical correction](precision.md) is included in this record. These counts cannot measure correctness on an unfamiliar photograph.

## Cost of the comparison

Each row includes both presentations of every photograph and all the earlier tasks. One RTX 4090 D served one model at a time. Energy counters include the whole board during the measurement interval and exclude host power. Reserved memory is the peak accelerator allocator reservation. The times describe bulk execution.

Model | Run s | Board kJ | Reserved GiB
---|---:|---:|---:
[Original](emit-original.json) | 3209.3 | 875.9 | 22.08
[Answer](emit-answer.json) | 2820.1 | 776.7 | 22.11
[Shuffle](emit-shuffle.json) | 2832.7 | 781.1 | 22.11
[Ink](emit-ink.json) | 2787.0 | 776.3 | 22.11

The [joint record](sealed.json) binds all 53,084 outputs before reference scoring. Original images, answer files and annotations remain private. The [calibration calculation](../fair-ink/protocol.md) studies the loss separately from the model's behaviour.
