# Learning from the same printed windows

[Source allocation](training-pages.json) · [Loss and schedule](optimization.md) · [Prespecified resource check](preflight.json) · [Three passes over four-cell groups](geometry.md)

In each training run the smaller model had to predict missing marks in printed windows. The 40.57-million-parameter question reader did not supply answers during this stage. The original page encoder supplied target representations and soft labels. The candidate had to paint with the teacher's frozen canvas and pass the painted result back through its frozen interpreter. The score below asks whether that interpreter gave all three components of the target address correctly. It does not require identical pixels.

Each model received the same 16,384 updates on batches of 128 windows. Each window had 768 places. The 1,610,612,736 input places included repeated and padded material. The loss covered 301,248,301 masked and 50,208,251 visible positions. Only the two narrow runs had identical initial parameter values. Each run used one RTX 4090 D and finished in its original process.

| Model | Trained parameters | Masked last 128 batches, out of 2,353,496 | Visible in the same batches, out of 392,251 | Updates, s | Process, s | Peak allocated, GiB | Board, kWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Shifted](paint-shift.json) | 454,208 | 678,984 (28.85%) | 365,079 (93.07%) | 947.41 | 964.91 | 1.309 | 0.0776 |
| [Fixed](paint-fixed.json) | 454,208 | 632,807 (26.89%) | 363,432 (92.65%) | 938.88 | 958.52 | 1.306 | 0.0769 |
| [Wide](paint-wide.json) | 1,532,032 | 878,695 (37.34%) | 371,587 (94.73%) | 1,058.39 | 1,068.46 | 1.728 | 0.0875 |

Moving boundaries with no additional weights coincided with 46,177 more recovered addresses than keeping them fixed on these training windows. Increasing width gave a further 199,711. The counts describe the same segment of the same training schedule. They are neither independent test scores nor evidence of the effect across initializations. The registered [passage comparison](comparison.md) tests whether this transfers to reading.

The parameter column counts the learned field and the training projection. It excludes the frozen teacher and its fixed interpreter used during learning. A separate question head replaces the training projection. The update time comes from the training ledger. Process time includes preparation inside the process. Integrating the cumulative counter for the whole graphics board between the first and last recorded steps gives a board estimate. This includes concurrent board loads, excludes CPU power and cannot establish the full cost of acquiring the teachers, page data or derived training tensors.
