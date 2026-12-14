# From a printed page to an answer location

[Architecture and controls](design.md) · [Input order](jobs.json) · [Objectives](optimization.md) · [Pretraining costs](pretraining.md) · [Paired comparison](comparison.md)

Each network took 13,575 updates on the same 67,442 question records. With repetition the training stream contained 433,430 questions. A step rewarded the sum of the probabilities of the correct intervals. A second term transferred the distribution of the large visual reader over **all** legal intervals. Thus even the model starting with random weights received information from a trained reader.

| Grouping | Selection parameters | Training hits out of 433,430 | Update time, s | Wall time, s | Peak GiB | Board kWh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Shifted](find-shift.json) | 381,666 | 160,662 | 380.24 | 391.06 | 1.528 | 0.0243 |
| [Fixed](find-fixed.json) | 381,666 | 147,185 | 376.08 | 384.90 | 1.530 | 0.0241 |
| [Wider](find-wide.json) | 1,461,538 | 227,417 | 386.43 | 396.06 | 1.812 | 0.0266 |
| [Without pretraining](find-fresh.json) | 381,666 | 134,238 | 380.41 | 387.94 | 1.528 | 0.0242 |

Training hits accumulate while the weights change. The teacher placed a correct interval first on 432,045 of these familiar presentations. These counts cannot predict the accuracy of the final reader on new questions. The comparison uses the final weights of every network.

Peaks count allocated GPU memory. Board energy is the change in the cumulative meter on the training card during the run. It includes other activity on that card and excludes host power. Training used one RTX 4090 D at a time. The costs above cover question training, including the teacher during that stage. They exclude the cost of preparing data, learning to restore missing glyphs and training the teacher itself.

The 381,666 parameters of the shifted reader include the trainable image and question layers. They occupy 1,529,632 bytes in the serialized checkpoint. The reader starts with ordered glyph pictures, returns the original pixels at the selected address, and has no conditional access to a teacher at inference. Segmentation of a camera photograph or optional spelling of the answer requires additional components.
