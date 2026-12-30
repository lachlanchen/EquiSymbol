# Training and decoding plan

This implementation fixes the [first-mark comparison](protocol.md) before the development or test predictions. The proof and its scope appear in [The first mark](law.md).

## Data and objective

Use every original admitted FairytaleQA training question once per epoch, in two complete epochs. The stored answer is the first human reference. Reconstruct page, question and response from the training alphabet of 704 distinct drawings. Input strings use the literal byte merges of the local checkpoint with normalization and recognition of extra tokens disabled. A control-like string in a story cannot become a role change. Here is the exact message, where the bracketed text names the two fields and the last newline follows the assistant role. Only the three delimiters are control IDs (151644, 151645, 151644). The system role is absent.

```text
<|im_start|>user
Read the story and give the shortest complete answer supported by it. Use the story's wording when possible. Write only the answer, without a label or explanation.

Story:
[page]

Question:
[question]<|im_end|>
<|im_start|>assistant
```

Preserve each answer exactly under the partner merges. If any piece splits a character or fails admission, choose the fewest admissible actions giving the original mark sequence. Break ties in ascending action ID order. Train by the within-batch mean negative log probability per target action including stop, restricted and normalized on the same admissible set used in generation. Stop has ID 151645. No prompt or padding loss. Project the paid positions only. Save a training-only count of noncanonical segmentations.

The frozen language body uses BF16 parameters and scaled dot-product attention. Discard the unused vision branch. Use the [existing low-rank update](../../../equisymbol/visual_dialogue/network.py) with rank 32 and unit scale on the query, value, attention output and MLP down projections of the last ten blocks. Store both factors and optimizer states in float32. The expansion starts at zero. Use PyTorch AdamW with betas 0.9 and 0.95, epsilon 1e-8, weight decay 0.01, clip gradient norm at 1. Peak learning rate 0.00012, linear ramp in the first 6% of updates rounded up and cosine decay to a tenth. Initialization seed 30270143. Shuffle with Python's Random seeded by 30270143 plus the zero-based epoch. Sort each successive pool of 256 by decreasing length, breaking ties by training index. Greedily pack up to 16 requests and 4,096 right-padded input positions. Shuffle the batches with the same generator. No truncation. The terminal weights are the only candidate.

## Checks before fitting

Run the executable tests and the kernel check. The GPU check uses training examples only. Require exact zero-update agreement, invariance of the first prediction under a change to a future target, finite gradients on the updates with none on the inherited network, and a finite update changing its state on the largest padded batch. Compare left-padded cached decoding at the first and second positions on three training cases against full teacher forcing. Record top decisions and require each total variation below 0.15 and maximum logit displacement below 2 (BF16). Reject a mixed path residual above 0.000001 nats. Run both the native and language calls on two original training inputs. Discard the entire process. The production fit must reproduce the original initialization digest.

## Inference and costs

Use the same greedy rule for all systems. Ties go to the smaller language address. The visual expert runs in the previous BF16 autocast. Preserve the previous position posterior in double precision and recompute the small causal prefix states in parallel with the hypothetical space. At the 192-mark physical limit return all guidance to the language body for a final stop opportunity. A strip crossing this boundary is recorded but never painted partially. Score that case as incomplete. Use double precision segment maxima and log sums over the actual admitted actions. Keep leftover mass by summing unassigned events, without subtracting nearly equal totals. Preserve chosen IDs, corresponding physical strips, all three path scores and stops.

In the screen panel, the comparison uses the original eager page camera. Compare both proposal packets and cut coordinates with the earlier result before scoring. Cost the optical pass, model loading, adaptation and co-batched answer generation separately. The common language body keeps the pretrained parameter table even for excluded actions. Neither a free language model nor an uncounted external answering service is assumed. The deployment check is conditional on the original score gate.

[First-mark runtime](../../../equisymbol/first_mark.py) · [Position filter](../../../equisymbol/first_mark_visual.py) · [Decoder](../../../equisymbol/strip_author.py) · [Schedule](../../../research/first_mark/learning.py)
