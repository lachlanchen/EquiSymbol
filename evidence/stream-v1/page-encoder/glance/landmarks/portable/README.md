# Compact retrieval with repeated marks

[Reader and weights](../../../../../../models/glyph-stream/landmarks/) · [Accuracy in four collections](../) · [Design](design.md) · [Replay](result.json) · [Paired timing](agreement.json)

The reader measures which small runs of visual symbols the question and page share. Each distinct matching run contributes one unit on each side. Its occurrences divide the available weight. The [C++ implementation](../../../../../../radial/stream_budget_cpu.cpp) applies both learned projections and returns the original glyphs at its selected address. CPU retrieval works without PyTorch. Compiling the kernel needs a C++17 toolchain, AVX2 and FMA on the measured Linux system.

## Agreement

The [replay](../../../../../../research/check_landmark_cpu.py) compared both the intact and the erased question for every request. Of 6,566 outputs, all 6,566 had the same endpoints, exact RGBA bytes, protected message and terminal edge as the archived GPU results. The largest absolute score difference across 311,110,122 legal intervals was 0.00003338. The largest difference at a selected address was 0.00001526. These are empirical checks, with no guarantee on an unseen near tie. The first timing harness passed a string into a synchronization function that expected a device. Repeating the complete run with the corrected harness left the weights and reader unchanged.

The public page method ran on all 3,283 intact questions. Median latency was 5.49 ms and mean latency 7.32 ms, after converting the questions and pages to glyphs. Building and opening the library took 1.632 s. Loading the weights afterwards took 3.46 ms.

## Matched timing

The [comparison](../../../../../../research/verify_landmark_times.py) checks exact position, length, output image digest and protection bytes for each matched request. The first run warmed each implementation. The other five runs used the same 64 questions with a prepared visual input, one request at a time.

| Implementation | Median pass divided by 64 | Mean over 320 | Median over 320 |
| --- | ---: | ---: | ---: |
| C++ on one CPU core | 3.84 ms | 3.88 ms | 3.88 ms |
| PyTorch on one CPU core | 9.13 ms | 9.98 ms | 9.32 ms |
| PyTorch on one RTX 4090 D | 6.42 ms | 6.64 ms | 6.38 ms |

The full reader used 538.76 ms on the CPU and 16.40 ms on the GPU by the first measure. The small C++ implementation thus took about 1/140 of the full CPU reader's time here. This comparison combines two changes, a smaller network and a different implementation. PyTorch alone yielded a 59-fold speedup on CPU and a 2.55-fold speedup on GPU. The [accuracy measurements](../result.json) show a substantial remaining English gap. The timings exclude camera, layout, rendering, an optional unknown-glyph transcription, model loading and interprocess traffic. They say little about training throughput, batched generation or chat.
