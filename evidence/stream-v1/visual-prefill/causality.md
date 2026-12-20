# When the reader can look both ways

The reader can reconsider the first word in light of the last one. If the last state were to include the first answer token during training, the measured advantage could come from seeing the answer. The [Lean development](../../../research/formal/VisualPrefill.lean) identifies the boundary that keeps the comparison meaningful.

## Claim

Assume that each of the two stacks around the reading layer is a deterministic causal state machine. Its state can grow with the transcript, including all keys, values and clocks. Fix the image features, question tokens, their positions and the starting state. Between the stacks let any length-preserving function replace the question states using **only** the complete question. It may depend on every question position.

* One pass with the training answer appended gives the same two final caches and all the same output states as first processing just the question, then consuming the answer without running that function again. This is `train_prefill`.
* Any subdivision of the continuation gives the same caches and outputs. Apply `resume_append` at each cut.
* Replacing any future segment by another segment, even of a different length, preserves every output state through the last common token. In particular, replacing the entire answer preserves the state that predicts its first token. These are `causal_after_reading` and `replacement_invariance`.

The proof derives the composition identity by induction over the tokens processed in each stack. Splitting the lower output at the actual prompt length then isolates precisely the list seen by the visual reader. The same induction applied above the cut gives the cache identity. Extending the mask by **one** position can reveal the first answer. In `boundary_sharp`, two copying stacks and a reversing reader suffice.

## Implementation boundaries

The [reading layer](../../../equisymbol/visual_dialogue/second_look.py) computes positions among valid request cells. It masks keys, zeroes non-request activations after each layer, leaves answer states unchanged and removes its prefill hook before continuing. The [implementation tests](../../../tests/test_visual_prefill.py) include comparison after shifting the padding, influence from later prompt cells, and zero gradient from the reply cells to an early prompt update. The [preflight](../../../research/visual_prefill/freeze.py) changes the supplied answer IDs on real training batches before and after discarded fitting steps.

The theorem concerns fixed weights, abstract causal stacks and exact evaluations. It assumes the request and vision features have no external access to answer tokens. It does not establish independence of fitted weights from training answers, correct masks in a kernel, bit equality under different numerical batching or better language performance. Those checks have their own measurements.

[All nine checked declarations](proof.json) can be replayed with Lean 4.12 and the indicated mathlib checkout.

```bash
python research/check_stream_theory.py VisualPrefill
```
