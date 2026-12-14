# Learning to answer with visible marks

A [visual writer](design.md) starts with a page of pictures and decides whether to draw, lift an interval from the page, request information or end its reply. It takes its own ink back as input. The controller does not receive the character identifier of a freshly drawn picture. A separate classifier supplies a differentiable training signal and can read the final ink. The classifier can reward features that do not help a human reader. The [free response comparison](free-generation.md) evaluates complete replies separately from the conditional predictions here.

## Training record

The two RTX 4090 D devices completed 165,707 optimizer updates in 5 h 4 min 26 s of service time. The run started with [page pretraining](../method.md). It used all five registered exposure layers, including 8,396,580 distinct **row addresses** on the first pass. Different rows can share documents or questions. The [source counts](batches.json) cover 8,267,140 ordinary and 129,440 illustrated pairs at admission. The 12,384 overlength ordinary pairs remain excluded. Both the terminal weights and the latest optimizer state are retained locally. No candidate was selected on a held response.

| Collection | Passes | Presentations | Input positions | Target actions |
|---|---:|---:|---:|---:|
| spans | 9 | 1,892,097 | 1,636,147,890 | 3,823,893 |
| passage | 5 | 776,905 | 161,189,005 | 5,987,605 |
| shelf | 5 | 11,008,965 | 1,969,160,405 | 93,057,135 |
| transducer | 11 | 101,266 | 4,050,761 | 257,004 |
| pictures | 5 | 1,601,275 | 179,521,965 | 90,559,235 |
| parallel | 3 | 9,130,410 | 886,605,885 | 695,801,232 |
| numbers | 3 | 1,740,567 | 39,510,651 | 25,781,379 |
| scholar | 5 | 1,181,950 | 566,844,505 | 21,646,670 |
| curated | 3 | 822,867 | 131,851,128 | 124,069,683 |
| conversation | 3 | 2,443,671 | 674,696,649 | 192,772,929 |
| instruct | 3 | 1,264,131 | 1,378,574,766 | 732,795,186 |
| illustrated | 17 | 2,200,480 | 1,028,238,795 | 17,464,627 |
| Total | | 34,164,584 | 8,656,392,405 | 2,004,016,578 |

The [exposure audit](fit-audit.json) reconciles all 1,295 progress records with the [five-layer schedule](schedule.json). It checks rendered lengths, end events, finite block losses and pre-clipping norms, 4 exported snapshots and all 179 model tensors against the last recovery file. All optimizer states are finite with the same step count. A preliminary [schedule check](plan-check.json) exited before the first update because the worker compared a tuple to the same list of devices read from JSON. Its correction left the task order unchanged.

## Cost

The 54,752,710 trainable scalars occupy 219,027,408 bytes in the final float32 weights file including metadata. A complete original route also needs the 908,352-parameter optical encoder, and 460,117 further frozen parameters if the learned interpreter is used. This does not include a rendering atlas, a document collection, page segmentation, training-only assets, or the cost of any independent comparison system.

The [one-device trial](check-1.json) with two accumulated microbatches projected 5.69 hours. The same [two-device trial](check-2.json) projected 4.73 hours. Each included 425 reset optimizer updates. The full run used two devices. Summed step blocks took 17,983.9 s. Peak PyTorch allocation was 6.84 GiB per GPU, cgroup peak 9.79 GiB and swap zero. The two cumulative GPU meters increased by 4.218 and 4.016 MJ in 18,259 s, or 2.287 kWh combined. These are whole-board deltas, including any concurrent workstation clients. They exclude CPU energy, data preparation, optical and page pretraining, probes and subsequent evaluations.

## What the training monitor measured

For each of 1,290 ordinary development requests, the model saw the correct visible history up to the decision being checked. This is easier than continuing from an earlier mistake. Its combined conditional negative log terms per action fell from 13.192 to 1.851 nats. Those terms omit the pixel error and task weights. They are not normalized likelihoods for every possible image. All events were correct on 367 requests at the last step, up from zero. The teacher-conditioned event choice was correct at 103,042 of 112,932 positions. At 67,505 of 95,117 drawing positions both event and decoded character matched. For the 16,397 copy events, 4,807 decisions recovered both addresses and the correct event type. Of 1,290 required end decisions, 1,203 were correct.

The largest measured gap in these conditional predictions is choosing an entire span. The [learning curve](curve.json) and [terminal record](fit.json) contain all intermediate measurements, including declines. The [audit implementation](../../../../research/audit_stream_pens.py) reads the original optimizer checkpoint and training records without generating an answer.
