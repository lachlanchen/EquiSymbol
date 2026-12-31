# Reusing the operation that reads a line

Lines now offers an accelerated reader for pictured English passages on a single GPU. On 768 requests it took **13.71 s** in place of 18.34 s. It preserved all 543 exact answers and the errors. The same question can be supplied in print or as a separate picture.

[Plan](protocol.md) · [Readings and clocks](measure.json) · [Checks and intervals](result.json) · [Runtime](../../../equisymbol/line_replay.py) · [Earlier pictures and scores](../screen-energy/)

### What changed

A line of one width follows the same schedule of operations as a different line of that width. The schedule can survive between reads even when the letters change. CUDA records the line sensor for up to 32 distinct shapes. Each invocation supplies fresh optical data. Other shapes use the ordinary sensor. A second change decodes simple opaque RGB screenshots and projects them to ink together. Other image formats keep the general loader. Both paths keep addresses back to the original image. A reader holds temporary work buffers and should serve calls serially.

### From two PNGs to an answer

Each trial passes the original question and page through the sensor and language model, stops or declines, and produces checked glyph packets. The indexed route reconstructs individual source cells on demand. No page recognition, question or answer was taken from a cache. One request ran at a time on one RTX 4090 D, with one host core. The table gives means over three passes in balanced order and the median and 95th percentile over individual requests.

| Reader | s per 768 | ms per request, median / p95 | Board J per 768 |
|---|---:|---:|---:|
| Indexed | 18.336 | 22.24 / 36.55 | 1,809 |
| With RGB projection | 15.250 | 18.49 / 29.05 | 1,575 |
| With projection and graph replay | 13.705 | 16.31 / 27.45 | 1,432 |

The ratio of original to new time was **1.338** (paired 95% interval 1.296–1.380). The board energy ratio was 1.264 (1.224–1.307). The intervals resample twelve blocks of the same passages across all passes. The model and indexed reader took 3.936 s to restore. The extra setup took 0.297 s. New shapes encountered after warm-up paid for their recording inside the clock. The run recorded 7,248 replays and 540 ordinary launches. Peak allocated GPU memory was 766,990,336 bytes. These are resident request clocks. They exclude process startup, network service and exporting every glyph. The separate full export check cost a median 8.84 ms on eligible intact requests with graph replay. Joules come from the GPU board counter. CPU and host energy were unavailable.

### Fidelity

The comparison included 2,884 single questions per method, counting four warm-up cases, exchanged pages and repeats, plus 48 checks with a second question. Visible decisions and packet bytes agreed with both the running indexed reader and the original release. The complete crop tables on the first pass agreed. Some probabilities shifted. Against the running control, 1,613 of the 2,884 graph records differed numerically, with maximum absolute change below 0.00000066. Against the archive, 1,657 differed at that tolerance. Threshold decisions on new documents can still change. Use the original reader when exact reproduction of intermediate values matters.

### Scope of the energy comparison

In an earlier run on the same images [Qwen3-VL-8B-Instruct](../screen-energy/result.json) used 103,465 board J and 368.93 s for 267 exact replies. Dividing those measurements by the new ones gives 72.3 times the energy per request and 26.9 times the time per request. Counting exact replies per board joule instead gives a ratio of about 147 in favour of Lines because its exact count is also higher. This last calculation is retrospective and sensitive to task, prompt and accuracy. It compares separate clocks on a narrow extractive task. It cannot establish a 100-fold reduction in energy per request, a gain in general language ability or the cost of an interactive service.
