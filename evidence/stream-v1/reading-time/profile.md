# From an encoded page to a visible answer

[Full cost of a standalone question](../alphabet-attention/) · [Same-page reuse](../open-page/) · [Reader and training material](../reading-transfer/)

The compact paragraph reader takes 5.18 and 4.71 ms at the median on its two print conditions. It would need a mean of about 3 ms per request on the same documents to match one hundredth of the generator's total time. Reusing an already opened page saves work on follow-up questions. We want an independent first answer, including decoding the image, finding marks, reading, selecting, extracting, and spelling the answer.

## Locate the work

Use only the first 32 training entries from the original numerical check of the [streamed reader](../alphabet-attention/protocol.md). Use the same two encodings and original Interaction weights. No other page, previous answer, precomputed boundaries or target enters a request. Use a single CPU thread, one RTX 4090 D, 20 GiB host, 19 GiB allocated on device, no swap and at most 30 minutes. Perform one complete warm pass followed by five passes alternating traversal order. Time the original complete method and its decomposition separately. Record physical evidence, chosen interval, emitted forms, probability and spelling checks on every repeated response. Keep source and response images private.

For the decomposition measure consecutive operations and synchronize at device boundaries. Record the combined cost of the recurrent encoder and choice, including transfer of the answer coordinates, as a single stage. Include conversion from question text. Group every image band on the same query. Charge the full cost of extracting the answer even if its spelling is uncertain. Report time shares and per-request medians separately. Synchronizations may slow down a decomposed read. Only the unmodified end-to-end method is a baseline.

## Decision

Use these measurements to choose the largest removable costs of a whole request. Preserve the original pixels, unknown signs and the full quality standard. Establish a separate decision rule before scoring another execution design on evaluation pages. An improvement on the training timings alone cannot change the active reader or support a speed claim. The measurement has no held quality outcome.
