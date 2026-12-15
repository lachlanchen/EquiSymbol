# Reconcile two numerical checks before opening target boxes

The archived [responses](freeze.json) were committed to 847b683fb1ce3dd5081f84ed30ddcadb314b3a9bf6cc632f7b602e51450aa71f before this note. The original CPU audit reached a maximum discrepancy of 0.00013578362515886955 by development page 24. The discrepancy is between a saved probability and a normalization of the same logits in higher precision. This exceeds the original software check of 0.0001. Let that checker finish, publish its failure and retain its code. No ground-truth scoring has run. No prediction, fit or model-selection change is allowed.

## Additional audit

[Production](../../../../../research/emit_book_point.py) uses float32. All positions and abstentions are chosen by argmax of logits. Neither the model nor the registered grading rule thresholds a normalized probability. The two numerical questions can be checked separately.

1. Replay **every** original page, key and model variant at the original chunk sizes. Compare the output scores after applying the original float32 softmax. Require **zero** disagreement in the saved probabilities for the selected class and the absence class. Check every chosen identity using a separately implemented first maximum. Independently recheck every returned visual address, packet, rectangle, crop digest, OCR control, raw control and paired input as in the original verifier.
2. Normalize the archived policy logits in float64 in two ways, using the direct stabilized vector sum and Torch's double implementation. Require agreement to within 1e−10 on both probabilities, including the absence class. Record the maximum absolute difference from float32 and every count exceeding the original threshold. Check whether the original sum of the entire float32 probability vector, evaluated in float64, deviates from one. No corrected numbers enter any original record.
3. Only if both checks succeed and the original exit is documented may the additional checker issue a verified address receipt. Keep the result of the first comparison explicitly false. Release must distinguish exactly reproduced decisions from approximate probabilities, even if all decisions agree. The scores remain uncalibrated. The portable checks compare to the recorded float32 answers and report differences.

Reuse the same three-hour, five-GiB single-core bound. The [primary endpoint and comparisons](evaluation.md) remain fixed. If any choice, physical address or same-precision probability differs, stop before grading.
