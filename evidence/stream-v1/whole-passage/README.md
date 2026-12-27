# One answer in two prints

Training for a complete answer improved the square print. It did little for passages that had to be read correctly in **both** prints. On 182 passages from six novels the initial reader gave all four correct answers 44 times. Ordinary training gave 45, and weighting difficult decisions more heavily gave 42. We kept the initial [Plane reader](../../../docs/read-together.md).

[Study plan](protocol.md) · [Training](fit.json) · [Answer counts and intervals](result.json) · [Independent reconstruction](recount.json) · [Proof and limitations](method.md)

## Two ways to teach the same reader

We used 11,633 Chinese questions from the training partition of [BiPaR](https://aclanthology.org/D19-1249/), each printed in a square grid and in proportional type. Evaluation used 182 further passages from its test partition after the [earlier 192](../novel-pages/). The evaluation passages are new to this comparison. They are drawn from the same works. The pretraining exposure of the inherited model is unknown.

Starting from the same frozen [Plane rotation](../reading-rotation/) on Qwen3-VL-8B-Instruct, each fit replaced 81,920 normalisation coefficients in the last ten blocks. The two readers saw the same 9,548,242 input and answer positions, including 158,040 supervised actions. At each step the loss used the assigned history. Evaluation used the writer's own visible output and a maximum of 128 decisions including the closing action.

Mean averages the negative log probabilities of the required actions within each question. Tilt uses the log of the average of their reciprocals, an instance of [tilted empirical risk](https://arxiv.org/abs/2007.01162). One uncertain decision can lose a whole answer. The [formal result](../../../research/formal/CompletePath.lean) supplies a sufficient condition for greedy recovery of two paths, including both stops. It does not establish which training rule better predicts unfamiliar answers.

## Answering two questions about each passage

| Reader | Grid /364 | Proportional /364 | Same question in both /364 | Grid pair /182 | Proportional pair /182 | All four /182 |
|---|---:|---:|---:|---:|---:|---:|
| Plane | 198 | 200 | 170 | 60 | 58 | 44 |
| Mean | 214 | 204 | 182 | 69 | 56 | 45 |
| Tilt | 211 | 200 | 176 | 67 | 54 | 42 |

Mean gained 12 and lost 3 grid pairs against Plane. The difference was 4.95 percentage points, with a paired 95% interval from 1.10 to 9.34. It gained 6 and lost 8 proportional pairs. For all four answers it gained 6 and lost 5, with an interval from −2.75 to 3.85 points. Tilt gained 6 and lost 8 against Plane, and gained 3 and lost 6 against Mean. The corresponding intervals were −4.95 to 2.75 and −4.95 to 1.65 points. These 10,000 resamples keep the questions and prints from one passage together. They condition on the books and one training order. The grid comparison is secondary.

All 728 intact replies per reader were readable and stopped. Across the two prints, Plane returned 98 strict fragments and 52 extensions of an accepted answer. Mean returned 95 and 47. Tilt reduced fragments to 77, but returned 56 extensions. A shorter fragment count can accompany a lower score for complete passages. Each individual erasure condition produced at most 4 exact answers out of 128. Erasing the passage left zero for every reader in both prints.

## Cost and release

[Preparation](data.json) took 1,434.5 seconds and [preflight](trial.json) 45.6 seconds. Together the two fits took 4,694 seconds for 1,455 updates apiece on one RTX 4090 D. Peak allocated device memory was 17.19 GiB. The board counter advanced by 1.381 MJ during the fitted run. It includes other board activity and excludes host power. The two 165,592-byte states replace vectors in a model with 8,767,123,696 parameters. Their storage does not measure the size of the reader.

Generation of 1,240 answers per method including erasures took 270.9, 273.6 and 306.7 seconds with startup for [Plane](write-plane.json), [Mean](write-mean.json) and [Tilt](write-tilt.json). A separate [recording interruption](archive.md) cost approximately 56 seconds. The [joint check](sealed.json) covered 3,720 records before reference scoring. All 18 paired estimates were independently reproduced. No model was selected from an intermediate epoch. The passage text, image streams, generated replies and new coefficients remain on the research machine.
