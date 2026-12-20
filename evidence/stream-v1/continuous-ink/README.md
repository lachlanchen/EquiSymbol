# One GPU replay between two glyph decisions

[Design](protocol.md) · [Implementation](../../../equisymbol/visual_dialogue/continuous.py) · [Attention check](attention.json) · [Exact histories](trial.json) · [Full measurement](result.json) · [Browser](browser.json) · [Proof](logic.md)

The earlier [segmented writer](../visual-replay/) launches 29 graphs per recurrent step and repeatedly joins the live history. This version keeps every new key and value in its final place. A device-side length tells each of the 28 attention layers where the actual history ends. The graph does not see another reader's words or a stale continuation. The writer still emits real glyphs and reads them back before advancing. The first reading of a question is unchanged.

## End-to-end results

We timed each path four times on the same 52 requests with their original limits on one RTX 4090 D. Each pass included opening the pictures and constructing the answer packets. Cold start was measured separately. The clocks are medians over complete passes. The answers of the two models differ in length, so compare the two paths **within** each reader.

| Model | Decisions | Segmented | One replay | Median seconds saved | Board energy, kJ |
|---|---:|---:|---:|---:|---:|
| Original Qwen3-VL-2B | 4,381 | 34.156 s | 32.729 s | 1.428 | 8.166 → 7.946 |
| Prediction | 505 | 8.227 s | 8.057 s | 0.170 | 1.859 → 1.794 |

There was a cost. Graphs and workspace held 497,748,480 additional bytes over ordinary inference compared with 9,593,856 for segmented execution. Construction added 0.600 and 0.885 seconds respectively. At the observed medians the extra time pays back within one full panel on the original weights and six on Prediction. The shorter timings overlap across passes for Prediction. These measurements support an optional mode for sustained use on the tested device. They do not establish a speed advantage on every workload.

## What stayed fixed

- All 202,752 attention entries matched on 99 lengths up to 4,096 positions. Changing unused memory left every output unchanged.
- The two histories stayed separate on the real five-turn check with both weight sets.
- All 742,359,296 scores matched at 4,886 decisions. This includes the scores of actions that lost. Complete answer packets matched the original 104 untimed records and all 832 timed observations matched during replay.
- Chromium returned identical replies on 12 ordinary, 11 book and six mixed requests. All 582 decisions reached the same stops and produced the same original and displayed streams and PNGs. An incorrect answer remains incorrect.

The implementation uses the [pinned PyTorch flash operation](protocol.md) with BF16 and this backbone's grouped attention layout. The [proof](logic.md) covers the addresses, writes and tied decisions. It does not prove floating-point agreement for other libraries, hardware or prompts. Use the ordinary CPU or GPU path on an untested configuration.
