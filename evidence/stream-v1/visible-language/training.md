# Training one reader across two segmentations

[Design](protocol.md) · [Alignment](geometry.md) · [Gradient and memory check](preparation.md) · [Optimizer](../../../research/visible_language/learning.py) · [Training](../../../research/visible_language/train.py)

Three runs each made **32,388 updates** from the same weights. Each used three traversals of 335,002 questions, including 45,842 pairs in each traversal. At the first batch of every three the reader took its usual word input. At the next two it took consecutive triples of marks from the question and from the passage. Every pass kept the original answer coordinates. Across the run, 335,178 presentations used words and 669,828 used triples. The same spatial mask hid 42,484,543 mark positions per run, counting repetitions. The three order digests, mask counts per traversal and final mask generator state agree.

The instructor read the full page. **Answer** learned to locate answer intervals from the labels and instructor. **Predict** also learned to reconstruct the instructor’s centered representations at the hidden positions. **Moved** received the same auxiliary task after shifting the instructor’s targets by half the passage. All runs used the same paired assignment objective.

| Reader | Wall seconds | Board kJ | Allocated GPU GiB | Peak host GiB |
|---|---:|---:|---:|---:|
| [Answer](answer.json) | 803.2 | 232.5 | 7.18 | 5.36 |
| [Predict](predict.json) | 822.8 | 238.7 | 7.26 | 3.75 |
| [Moved](moved.json) | 821.6 | 238.6 | 7.26 | 2.42 |

The three training services ran in sequence on one RTX 4090 D with one CPU core each and no swap. Board energy includes other board activity between samples. The GPU column gives peak tensor allocations. The host column gives the control group’s memory peak. The disposable trial and subsequent evaluation are separate.

Each fit included 11,500,964 trainable scalars. Dropping the prediction layer leaves 11,353,508 scalars plus 3,145,728 code assignments in the reader. Dropping the word table as well leaves 11,253,284 scalars and zero word assignments. Both exported readers reproduce the training program’s final grid scores on 32 training rows in CPU float32. The application additionally needs the camera, optical features, marking and writing components. Its full inventory and reading results determine whether a substitution is useful.
