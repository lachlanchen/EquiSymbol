# Reading without word boundaries

[Design](protocol.md) · [Checks and resource measurements](trial.json) · [Questions as print on a separate page](../printed-pairs/sources.json)

Both input paths learn from the same 335,002 questions, including 45,842 passages with a second question. Answer, Predict and Moved have identical schedules of 32,388 updates. The grid path divides the question and the body separately into groups of three marks. For each masked region, Predict learns to reproduce the contextual features that the teacher assigned to the same positions in the intact page. Moved uses another position. The teacher needs word features at training time. The independent grid edition must work with its word dictionary removed.

On one 4090 D the preliminary run exercised the first 32 batches and two further batches. The three estimators projected 764, 799 and 750 seconds respectively for the training loop. Peak allocated memory in this check was 7.26 GiB. The three checkpoint restores passed. All preliminary updates were reset before the measured comparison. In the numerical fixture the largest discrepancy in gradients was below $3.4\times10^{-20}$.

The [two-image experiment](../printed-pairs/protocol.md) uses the earlier six-block reader, independent of this training. It supplies the question as a separate print in a different typeface from the passage. All 2,856 pairs on the 357 previously studied articles could be prepared. This count measures available inputs.
