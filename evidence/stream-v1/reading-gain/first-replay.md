# First attempt to measure the fitted reader

The reader finished training and produced the [terminal digest](fit.json) `8f2eb36aeac2ac2b7ec1bd3d1c01ab45a7afa9c8cd401eb0ee03457798bcc30d`. The first separate verification stopped while combining the base vector's squared norm with the squared norm of the change in the following operator. Both fields had the name `energy`. The first block could not be recorded. There was no result file, no optimizer update and no held answer. [Previous calculation](https://github.com/lachlanchen/EquiSymbol/blob/f3ccef7c/research/reading_gain/replay.py) SHA-256 `17a6e47bd78523e3fd70cff29a26b9e2fcd90910a5024c9cebac9731d92871d5`.

The replay uses `base_energy` for the vector and keeps `energy` and `direct` for the operator. A three-channel regression test covers both quantities together. All numerical operations, thresholds and stored model values are unchanged.

The stopped attempt took 72 s by the host service clock, 44.850 CPU s, 14,881,615,872 bytes peak host memory, no swap, one 4090 D. It ended before the second board energy sample. These costs are additional to the measured replay. Training and request generation have separate receipts.
