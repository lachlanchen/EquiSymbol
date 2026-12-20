# CPU restoration check

The first [training implementation](https://github.com/lachlanchen/EquiSymbol/blob/f6336ff4/research/paired_ink/fit.py) ran all 3,840 updates. It stopped on the post-training CPU versus GPU comparison of eight training rows, before saving any weights. The run did not log the maximum difference. This attempt consumed 26.26 CPU seconds. The failed log has SHA-256 `d4454c08975760a44deb51efdc738edf671e46b2c0dba69c8a3181c3d9c7f46b`. No test question entered inference.

Repeat the original training schedule once. Keep its terminal state before testing. Log both the default comparison and the comparison with TensorFloat-32 disabled on the evaluation forward pass. Require the original 0.001 absolute tolerance on the latter and identical CPU and GPU decisions for the location and output. Preserve the precision settings actually used for training. This check does not change the training data, learning rule, evaluation questions or acceptance criteria.
