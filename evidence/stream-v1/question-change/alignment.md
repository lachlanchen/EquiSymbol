# Aligning the training questions

[Study](protocol.md) · [Training source map](alignment.json) · [Measured trial](timing.json)

The original question and entire passage fit the instructor on **328,674 of 335,002** examples, including 288,218/290,671 English and 40,456/44,331 Chinese. The paired projection retained 44,494 of 45,842 training pairs. All examples still enter the visual loss. Preparation took 171.0 seconds on one core and produced 561,025,212 bytes of private coordinates. The [source map](alignment.json) counts positions altered by the instructor’s tokenizer and unknown units by collection.

There are 559,892,482 scalars in the original [deepset checkpoint](https://huggingface.co/deepset/xlm-roberta-large-squad2). The first restoration stopped before making predictions because the checkpoint also contains a sentence pooler (6.06 seconds, 1.5 GiB peak host memory). The question answering network reads the last hidden states directly. Its 391 tensors use 558,842,882 scalars. The other two tensors are a 1,024 by 1,024 matrix and a 1,024-element bias. The loader now checks all 393 archived shapes against the active network plus those two entries. Every active tensor is required. The source digest, teacher revision and projection are unchanged.

A timed trial measured 65 batches on one RTX 4090 D. It projected 507.5 seconds of inference for 10,280 batches, with 75,066,592 positions including padding. This is additional training work. The visual reader stores no instructor weights and makes no call to it when answering.
