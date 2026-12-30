# Which parts of a visual answer can run faster?

The [indexed reader](../quick-reading/) uses the same trained network as the original English line application. It served 768 pairs of images in 18.03 seconds on one card. Taking the earlier 8B result as a scale, a hundredfold saving in time would require about 4.8 ms per request and a hundredfold saving in board energy would require about 1.35 J. Neither ratio has been measured at comparable quality for this implementation.

Before choosing an execution change, trace the existing reader on the first 16 document positions in the existing [screen study](../screen-energy/), all four original requests per position. Use the same order within the screen archive and four initial warmups. Require reproduction of all archived replies, input and output marks, selected positions and probability values on the same device. Read no references or grades. Reuse makes this an engineering diagnosis. Do not treat these requests as a fresh test.

Run once with normal request boundaries. Then in a separate replay measure the page and question cameras separately, the joint reader, and both answer packets. Include all input decoding. Synchronize the GPU between these parts. Separately capture cumulative CPU function profiles, which include waits and recording overhead. Avoid extrapolating any of these individual costs into a speed claim. Test any subsequent change on the full panel with fixed control and displacement trials.

One GPU, one processor core, at most 16 GiB process memory, zero process swap and 20 minutes. Retain only aggregate timing and checksums publicly. Preserve the original measurements and sign the execution change before any full comparison.
