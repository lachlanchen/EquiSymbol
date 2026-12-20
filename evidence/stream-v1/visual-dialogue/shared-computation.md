# Reading the input once for two learning objectives

[Question pairs](method.md) · [Original population](training.json) · [Input verification](prefix.json) · [Code](../../../research/visual_dialogue/features.py)

A pair of questions may differ by only one word. To isolate the effect of learning that difference, the two training procedures start at the same hidden states. The visual-language model reads each pictured prompt and its answers causally. A second pass with accessible text stops at the end of the prompt. There is no target answer in this second pass. The [device check](trial.json) also tested that changing a later answer did not affect its own first state.

We held the eye and first eighteen language layers fixed. The saved bfloat16 features make their computation reusable during training. The cost is private scratch storage. A deployed reader still runs all of these layers on fresh input.

| Quantity | Measurement |
|---|---:|
| Pairs | 16,384 |
| Prompt presentations | 32,768 |
| Pictured questions | 25,764 |
| Source and instruction positions | 12,547,892 |
| Supervised answer positions with stop | 589,192 |
| Positions with answers and padding | 14,134,176 |
| Positions in the separate privileged view | 5,517,624 |
| Stored bytes | 58,485,439,008 |
| Sum of eight process times | 1,769.47 s |
| Whole-card counter change across the eight runs | 419.64 kJ |
| CPU check of the complete archive | 68.97 s |

Whole-card readings include other activity on that card during each measurement interval. They exclude host energy and training of the original network. GPU memory allocated during this operation peaked at 4.69 GiB on one RTX 4090 D. The largest host memory charge was 11.51 GiB including page cache, with no swap. No gain in accuracy or serving speed follows from the shared computation.

The [eight records](prefix/) include covered steps, separate encoding and storage times, host limits and file digests. The complete [joint record](prefix.json) binds the sequence before either learning run. The activations remain local because they carry source and answer content.
