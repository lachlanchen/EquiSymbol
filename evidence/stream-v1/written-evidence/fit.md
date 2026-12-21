# Following a writer word by word

[Design](protocol.md) · [Location targets](partitions.md) · [Original run](initial.json) · [Update history](training.jsonl.gz) · [Replay](fit.json)

Three observers saw the same 13,888 presentations of 3,472 training paragraphs, in the same order, for eight passes. Each took 3,472 updates. Before uses a fixed view of the question (262,144 weights). Address reads the state at each written piece (393,216 weights). Across uses the same shape and initialization as Address, adding a penalty for disagreement with the projected target region. The frozen language reader is required for all three.

The first process restored all three saved states and wrote the log. Its final reporting call failed because input dependencies and output checksums shared an argument name. We retained those three states and recorded their hashes before any repeat. The [separate verification](../../../research/written_evidence/confirm.py) ran the identical training function into a temporary directory. All three state files and the entire compressed step log matched byte for byte. All later reads use the first states.

On one RTX 4090 D the repeat took 63.12 s to prepare features and 19.35 s to fit all three observers. The respective whole-board readings were 5.11 and 4.37 kJ. Peak allocated device memory was 11,838,153,216 bytes. The first process lasted about 81 s and lost its energy and device allocation measurements. These costs exclude the earlier language-reader fit and [extraction of writing states](queries.json). Reproducibility here concerns the saved weights and losses. Whether a location helps someone verify an answer requires a separate test on new pages.
