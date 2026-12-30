# First reader warmup

The first restore failed before the full reader answered its first warmup question. The adapter passed the tuple of four feature tensors as one argument. The error arose in the call to the attention layer and no response file was created. The private traceback has SHA-256 `0e5036bd3ba18a510d368af3442cd42ae09e6eeb62f02cf1a3d66fc1ae805c03`.

The corrected call expands the tuple as in the [original reader](../../../equisymbol/turn_reader.py). A regression test checks the window and its four arguments at two locations. Both comparisons keep the original fit, packing, policies and questions.
