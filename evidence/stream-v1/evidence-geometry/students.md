# Four layers to find a quoted answer

[Predictive objective](protocol.md) · [Teacher](teacher.md) · [Restored models](release.json) · [Independent requests](documents.md)

The twelve-layer teacher and each of the three four-layer students completed **32,388 updates on one RTX 4090 D**. Each used 335,002 questions in three traversals, for 1,005,006 question presentations. Every traversal contained 45,842 pairs, with both members asking about the same passage. The questions in the three Chinese training collections received twice the loss weight. These were the same questions, paired batches and ordering in all four runs. The first student traversal gradually removed eight blocks. Two more traversals used the four remaining blocks.

The students started with the same weights. Over the three traversals each covered 19,520,485 lexical runs comprising 65,990,918 individual marks. The [release program](../../../research/evidence_geometry/release.py) checked the masking generator state and per-update counts, the initialization and the training order. Each terminal checkpoint restored its original computational signature and reproduced the exported scores on 32 CPU examples. No student calls the teacher during inference.

| Reader | Learned entries | Model files, bytes | Fit, seconds | Board, kJ | Peak GPU, GiB |
|---|---:|---:|---:|---:|---:|
| [Deep](deep.json) | 31,165,916 | 131,792,541 | 928.1 | 268.79 | 8.22 |
| [Posterior](posterior.json) | 16,970,204 | 75,001,202 | 840.5 | 243.34 | 8.35 |
| [Forecast](forecast.json) | 16,970,204 | 75,001,201 | 855.3 | 248.52 | 8.42 |
| [Shifted](shifted.json) | 16,970,204 | 75,001,200 | 873.7 | 252.53 | 8.42 |

The cost columns cover the individual training runs. A student additionally depends on fitting Deep for initialization and supervision. The method also builds on the earlier visual models, quantized dictionary and pretrained language weights. The board energy counter measures the entire board over the recorded interval. It excludes host energy and earlier training. Each service used one host core and no swap.

A student has 13,824,476 floating-point parameters and 3,145,728 discrete assignments. The count includes the neural camera, pen, spelling path, projection, line model and reader. There are 58,443,632 stored parameter bytes. The larger file counts include model metadata and resources, and vary by two bytes across the short readers. The runtimes additionally register 135,671,470 auxiliary bytes. With the alphabet and fonts the shortest package occupies 92,397,834 bytes, excluding software and working memory.

Relative to the 2,127,532,032 learned parameters of the Qwen3-VL-2B-Instruct comparator, the count ratio for each short reader is 125.37. The readers locate and return portions of a page. The ratio says nothing about the cost of answering a question, the advantage of the predictive loss, general conversation or the quality of writing from memory.
