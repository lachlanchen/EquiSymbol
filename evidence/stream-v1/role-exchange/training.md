# Training on two questions about the same page

[Design](protocol.md) · [Training course](course.json) · [Admission](trial.json) · [Objectives](objectives.md) · [Restored readers](release.json)

Every method starts with the same [Predict](../visual-roles/) update. Each pass uses all 45,842 passages. Two questions cross four placements of the same two pictures per passage. Every update includes the complete set for each sampled passage. The three runs share the same order, starting parameters and learning rates. Each run makes 24,168 updates on one RTX 4090 D. The two columns of counts below describe locations during optimization, out of 366,736 presentations per pass. They do not measure transfer.

| Method | Pass 1 | Pass 2 | Wall (s) | GPU board (kJ) | Peak allocated (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Balanced](balanced.json) | 285,457 | 290,657 | 382.4 | 109.5 | 8.86 |
| [Mapped](mapped.json) | 283,900 | 287,540 | 467.9 | 129.2 | 8.87 |
| [Coupled](coupled.json) | 281,646 | 285,543 | 463.8 | 128.9 | 8.87 |

Balanced uses the average loss and asks the model to distinguish the two questions. Mapped also learns the original reader's distribution after moving each interval onto the changed page. Coupled gives half the weight of the answer loss to the hardest placement of each question. Only Mapped and Coupled use the original reader as a teacher during these runs. The energy readings are differences of cumulative counters on the same board during training. They exclude the host, data preparation and serving.

All three methods adjust 295,392 entries. Their complete readers each contain 21,220,863 learned entries including the camera. Each adapter file takes 1,186,000 bytes. The methods require no extra inference block or teacher. The count omits nonlearned tables and runtime buffers. The [release record](release.json) includes both installed assets and the larger footprint with support files. The [implementation](../../../research/role_exchange/) and public receipts retain the training conditions and digests. The study keeps weights and individual material private.
