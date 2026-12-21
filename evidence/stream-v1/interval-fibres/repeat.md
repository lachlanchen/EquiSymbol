# Repeating the export check

[Training plan](method.md) · [Protocol](protocol.md) · [Reset trial](trial.json) · [Check](../../../research/interval_fibres/recover.py)

The first complete traversal finished 10,796 updates for each condition. It covered 335,002 questions in 826.17 seconds of learning, before export. Both conditions had finished updating. The program wrote the first set of weights, constructed a fresh network, compared every parameter by name and bytes, and compared the scores. The parameters agreed. So did the first set of winning locations. In 29,596 of 1,966,080 cells the score comparison failed at relative and absolute tolerance 0.0001. The largest difference was 0.07535172. This ended the process with status 1 before it saved the second set. The one stored file is preserved separately with SHA-256 `b9f6442030a4179baf955b0428352502eb4a0fccadfe63ae55b0a6df72c6ac28`. The run produced no evaluation outputs. Its cost belongs in the account of the work.

## Test on the first training batch

Restore the one saved network twice. Compare the same instance with itself and with the other restore, alternating three times each. Use the original numerical path, repeat in single precision for the refinement, and repeat with deterministic GPU algorithms for the original mixed precision. Record differences at the input to the message layer, at both endpoint scores and after both normalizations. A short intervention reuses just the pooled input to the message layer, leaving the numerical method and other features unchanged.

If deterministic inference is exactly repeatable, require the unmodified export check with that execution policy. Rerun both learning conditions together from the registered seed and inputs, without using results from the failed run to initialize or select models. Use the same policy for both deployed readers. Exclude the failed pair from evaluation. If the check fails, identify the source of numerical variation before trying to measure answer quality. No reading of held answers for this decision. One GPU, one host core, 20 GiB host memory, zero swap, 1,250 seconds for diagnosis and the original ceilings for the full repeat.
