# Can reading and writing share all eight layers?

[Study design](protocol.md) · [Parameter counts](inventory.md) · [Translation method](news.md) · [Selection](news.json) · [Training trial](trial.json)

The [recurrent writer](../folded-writing/) improved reading on all four ordinary question sets. It still scored 0.1254 on the WMT19 news sample against 0.2729 for the larger model. This experiment keeps eight distinct writing layers under the same parameter limit by sharing the matrices with bidirectional reading. Neither path receives a transcript.

## Translation sample

The [WMT20 archive](https://www.statmt.org/wmt20/translation-task.html) supplies complete documents. Each item is a sentence with its paired translation. The method retains at least eight searchable characters on each side and limits each side to 191 original characters. The following counts refer to source sentences, except for the last column.

| Source | Original | Length exclusions | Overlap exclusions | Duplicate | Studied | Documents |
|:--|--:|--:|--:|--:|--:|--:|
| Chinese | 2,000 | 921 | 83 | 0 | 996 | 150 |
| English | 1,418 | 586 | 29 | 1 | 802 | 130 |

The screen covered both original and translated wording. It included the WMT19 sample and the training sources in the [selection record](news.json). No sentence was added to replace a lost one. Both directions exceed the required 256 sentences across at least 100 documents. This selection favours shorter sentences. It does not rule out repeated topics or paraphrases. The [program](../../../research/tied_writing/news.py) took 530.0 seconds on one CPU core with a peak of 8 GiB and zero swap.

## Capacity on one card

An RTX 4090 D processed the eight distinct stress batches, then 192 batches spread through all five training stages. The latter contained 2,371,961 supervised decisions. Their 23.87 seconds project to 20,602 seconds for all 165,707 updates. This is below the 23,400-second admission limit. Peak allocated device memory was 4.77 GiB. The complete check took 46.98 seconds inside the training program, using 9.10 kJ measured on the board. These figures exclude the full training run.

On fixed source memory the initialized writer reproduced the original decoder logits. Both the shared writing matrix and its reading adjustment received gradients. The new initialization reproduced the starting digest with an empty optimizer after the measurements. An earlier invocation exited during schedule import before a training batch. The [correction](../../../research/tied_writing/train.py) calls the original course constructor directly. No measured weights entered the comparison.
