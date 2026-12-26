# Teaching the first visible distinction

We fitted three updates to the same visual language model. Each saw 7,119 pictured questions about 4,096 photographs from the training portion of [MTVQA](https://aclanthology.org/2025.findings-acl.404/), distributed by [ByteDance](https://huggingface.co/datasets/ByteDance/MTVQA/tree/7cdca63ec6cd71cdd0b52f79fc3176bb9ce36a9) under CC BY-NC 4.0. This is a noncommercial research comparison. The examples, responses and fitted updates stay local.

## Why compare two questions?

A model could learn to read a prominent shop name and return it to every question about a photograph. Asking for two different details tests whether it associates each reply with the right request. **Answer** learns the full sequence of marks for each response. **Index** and **Paint** do the same, adding a penalty for favouring the crossed assignment at the first distinction. Index uses just the two action scores. Paint adds up the probabilities of all the actions sharing each distinct visible branch.

[The calculation](theory.md) conditions on one drawing of each kind. Any common multiplicative preference for one alternative cancels. The two choices could both have tiny probabilities, which is why all three fits retain the full ordinary writing loss. The decision in the [protocol](protocol.md) requires actual replies to held questions.

## What differed during teaching

Of the 4,096 photographs, 1,073 supplied only one usable question. Among 3,023 pairs, 62 had identical teaching answers. All 7,119 questions contributed to the ordinary loss. The remaining 2,961 distinct pairs also allowed a controlled measurement. At each teaching step we took the **same** Answer logits and calculated both assignment losses, before this step updated the weights.

| Comparison on those 2,961 teaching pairs | Count |
|---|---:|
| Absolute difference in the additional loss above 0.0000001 | 1,567 |
| Opposite signs of the log odds for the two assignments | 91 |

The sign reversals show that grouping by the drawing can change the preferred assignment. They say nothing about which rule writes a more accurate reply without the teaching history.

## Repetition and resources

The publisher's train and test splits contain 6,639 and 2,112 distinct photographs, with 37 in common. These 37 were excluded from teaching. Of 6,778 test requests, 1,297 have question wording shared with a selected training request, representing 513 distinct shared wordings. Repeated questions can refer to new images. Pretraining exposure to these images or strings is unknown.

The [training check](trial.json) compared all 81,920 gradient entries with direct differentiation and found zero differences. The [matched fit](fit.json) repeated the first update and completed 512 updates for each condition. The three final parameter hashes differ. Each fitted update takes 165,592 bytes. Inference also needs the existing 12,124,160-parameter Ink update and the 8,767,123,696-parameter Qwen3-VL backbone.

All three fits together ran for 3,835.2 seconds on one RTX 4090 D with one host core and no swap. Peak allocated GPU memory was 17.46 GiB. The whole-board counter advanced by 1,128.79 kJ over the 3,827.6-second monitored interval. These numbers exclude data preparation, the gradient check and generation.

[Source counts](data.json) · [Implementation](../../../research/question_contrast/) · [Learning rule](method.md) · [Assessment rules](scoring.md)
