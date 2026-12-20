# Reusing a decoding step while revisiting the current page

[Measurement plan](protocol.md) · [Timings and equality checks](result.json) · [Reader](../follow-ink/) · [Execution](../../../equisymbol/visual_dialogue/live_layer.py) · [Reproduction](../../../research/live_layer/measure.py)

The [page reader](../../../models/glyph-stream/follow-ink/) reads an image with a different number of visual positions on each request. Its learned attention operation occurs inside language layer 25 and changes as the answer grows. We captured the GPU computations before and after this layer separately. The intervening layer sees the current page and question. The initial reading pass and the selection and interpretation of every new mark remain live.

All **1,260** one-at-a-time requests to the released writer produced the same visible replies, decision streams and stops as the original execution. The archive matched byte for byte, including 9,269 decisions and 4,829,357 attention values. In separate tests we interleaved two open pages with a text conversation, with and without history reuse. Every vocabulary score, attention distribution and answer agreed in both seven-request tests. This permits reuse of the original reading grades. The test covers the recorded inputs and this installation.

## Repeated application cost

The first 16 English and 16 Chinese articles each supplied two questions in both typed and pictured form. The same 128 prepared inputs and 811 output decisions were used in every pass. After warming each implementation we alternated four times. The timed interval includes the visual and language networks, the visible writing loop and the spatial measurements. Energy covers the whole board during the interval.

| Device execution | Seconds for each pass | Median seconds | Median board joules |
| --- | --- | ---: | ---: |
| Ordinary | 20.128, 20.671, 21.601, 19.665 | 20.399 | 4,332 |
| Reuse on either side of the live layer | 16.097, 16.958, 16.130, 15.632 | 16.113 | 3,847 |

The median time fell by **21.0%** and board energy by **11.2%** on this repeated panel. The relative speed was 1.27×. The RTX 4090 D run used one CPU core and no swap. Loading took 5.705 s. Setting up GPU replay took 0.367 s and added 19,174,400 allocated bytes. Peak allocated device memory across the study was 4,499,769,856 bytes. Separately reconstructing the panel and its input streams took 25.90 s. These costs are excluded from the four repeated passes. An application starting cold, handling other lengths or running on another device may see different savings.

The [acceptance conditions](protocol.md) passed. Replay is eligible as an optional execution mode for this reader. It changes neither the number of parameters nor the attention policy.
