# Predicting a line of writing

[Line](line.safetensors) reads the final observed prompt position at the boundary of blocks 25 and 26 of Qwen3-VL-8B-Instruct (blocks counted from zero). It predicts that a pictured request will have a reply fitting a single 1,120-pixel line. No reply or language label is supplied when answering.

A score above one half selects [Plane](../reading-rotation/plane.safetensors) for this conversation. It makes the selection before running the final ten blocks of the prompt. Otherwise the same backbone continues unchanged. Neither a second answer nor a second model is needed. A fresh question can change the selection.

* The forecast has 4,097 learned numbers and occupies 16,460 bytes. The two components together use 86,017 fitted numbers in addition to the 8,767,123,696 frozen parameters.
* [Token](token.safetensors) is an independent training control with a target of a pictured request and at most 16 output tokens, excluding the stop. [Study design](../../../evidence/stream-v1/writing-span/protocol.md)
* [Fitting](../../../evidence/stream-v1/writing-span/fit.json) on 32,768 requests took 196 seconds on one CPU core, including the 34.4-second joint solve. These times exclude producing the shared activations and fitting Plane. Rounding both forecasts to float32 changed zero of the training decisions.
* The two training targets differed on 3,983 requests. The fitted choices differed on 3,684. Those counts measure disagreement. They give no credit for actually answering a question.

[Inference](../../../equisymbol/visual_dialogue/writing_span.py) · [What a shared threshold cannot recover](../../../evidence/stream-v1/writing-span/theory.md)

[Development results](../../../evidence/stream-v1/writing-span/) · [Installation and usage](../../../evidence/stream-v1/visual-values/usage.md)

Line answered both questions on 99 of 256 passages and 41 of 64 entries. Original reached 23 and 25. Seven of the nine requirements passed. The lower limits on the two translation differences missed the specified tolerance. This is an optional writer.
