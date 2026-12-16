# Resuming visual corrections

The [correction interface](../../../../../../guides/teach.md) can learn from a correction containing a book sign that the drawing pen cannot type. It can also continue after a user places an unfamiliar image at the beginning of a reply. The earlier image is part of the history in that case. It contributes no training target.

We tested the [full Shared writer](../shared/fit.json) on ten [prespecified training lessons](protocol.md) from one Chinese and one English training source. The two questions per language produced two printed answers drawn one mark at a time, a copied passage, a copied book drawing and a continuation after an intervening sign. All ten were representable. The 115 supervised actions included 99 drawings, six copied runs and ten endings. Every copied run had one source occurrence. Repeated occurrences were checked separately in the [loss tests](../../../../../../tests/test_ilm_lessons.py).

## What survived the restart

A disposable pen took two decoder updates at learning rate 0.0001 with 105 future-state predictions per update, at distance one and weight 0.5. The [receipt](result.json) records all three state identities at both checkpoints. Resuming after the first update reproduced the second update’s metrics, all 288 tensors in the optimizer state, the predictor and every weight and buffer in the writer. The fresh inference load reproduced all ten replies, including emitted cells, addresses and stops. Nine replies ended naturally. The English continuation from the edited prefix reached the 48-action limit.

The summed negative log likelihood of the ten teaching targets fell from 539.91 to 162.11 nats. Some individual examples got worse. The two corrections with an intervening sign went from 17.77 to 3.78 nats in Chinese and from 23.59 to 10.66 in English. These are values on the training examples. This check establishes restart and export behaviour. Performance on new questions needs separate evidence.

The exported pen was 218,749,600 bytes. Its 136,537,216 bytes of optimizer and forecast state are unnecessary for inference. The original camera, bank and other shared assets are extra. The check took 73.57 seconds inside the test, used 2,735,259,648 bytes of peak cgroup memory on one CPU and used no swap. The input pen stayed unchanged.
