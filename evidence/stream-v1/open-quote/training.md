# Learning local writing addresses

[Design](protocol.md) · [Question course](../answer-runs/training.md) · [Geometry of eight temporary signs](../local-glyphs/geometry.md)

## Reconstruction

Start from the original training index, compressed mark arrays and hash ledger. Exclude all calibration entries. Reassemble the three fields using the same run table, requiring agreement of the complete page, question and reference digests. An original unknown mark can have become a question mark in storage. Such a substitution fails the hash check. Pass only those lines where the new teaching prefix and the complete reply fit the existing limit. Use no transcripts from the held cameras for learning.

Within each row of the table take the first eligible original requests in stored order. The original course already places examples within a source and response class in hash order. If a class is too small retain the shortfall. Require at least 12,288 lessons before fitting.

| Source | Answer | Refusal |
|---|---:|---:|
| English SQuAD | 4,096 | 2,048 |
| Chinese translation | 4,096 | 2,048 |
| CMRC | 2,048 | 0 |
| Chinese question, English passage | 1,024 | 512 |
| DuReader Checklist | 256 | 256 |

The mark ledger retains the original order of occurrence within a field. Choose the number of distinct hidden shapes from 1, 2, 4, 8, 16, 32, 64 or 128 by hashing the original request address. Limit it to the number of available nonspace forms. A separate bit on half the positive examples gives first priority to shapes in the authentic answer. Otherwise the hidden list is independent of the reference. Break ties with a hash of request and mark. Hide every occurrence of each selected mark in both fields and the answer. After hiding, assign local numbers by first occurrence in the passage and then in the question. No part of the selection or its seed is supplied to the model. At evaluation the missing entries in the permanent alphabet alone determine the local addresses.

## Learning one set of weights for different dictionaries

Take the shape vectors of the first 128 ordinary singletons in the original register, in mark order. Subtract their centroid. Among frames of a regular simplex choose the least squared error orientation by orthogonal Procrustes. Its common scale is the mean of the 127 singular values. Use the same starting centre and scale on each side. Each score is the inner product of the current hidden vector with a writing row plus the offset. Every request uses its own local symbols. Positions with a name keep all prior instruction, spelling and stopping mechanisms. Only the active portion of a local table participates.

Fit with ordinary cross-entropy at every complete response decision including the final stop. Known and local rows compete before the quotation constraint. Use the recorded length grouping with a budget of 2,048 padded steps per batch, halving the budget if needed in the memory check, with a floor at the longest padded trajectory. Start a new model from the same state for each comparison. The base body, input projection, earlier low-rank reading weights and tokenizer stay fixed. Differentiate all the way through the body to the input rows. Use AdamW without weight decay, betas 0.9 and 0.95, clip the gradient norm at one, and use peak rates of 0.0005 for vectors and 0.01 for log radii and offsets. Warm up over 5% of batches and decay by cosine to a tenth of the peak. Use one epoch with a single terminal state.

Keep the weights, sampled index, order, per-update losses and gradient norms. Record a fresh optimizer step on selected training batches for memory, cache and numerical agreement. Reset it before either run. Recheck frozen tensors by content and verify both reconstructed input and output directions at restore. The same frozen and learned table must serve both writing alphabets, 8,286 shapes before the Chinese extension and 10,120 before the Latin extension. For deployment, use full named rows wherever possible.
