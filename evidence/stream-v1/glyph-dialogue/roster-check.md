# Verifying the public questions and private records

The first comparison of [frozen answers](freeze.json) with the source records stopped in the roster check. The public panel has four question descriptors per entry. The protected record shares the entry fields and contains the text reference. It omits those four descriptors. Looking for a field named `queries` in the protected record raised a KeyError before answer grades or a result table were produced. This invocation used 34.398 CPU seconds.

The [corrected check](../../../research/grade_stream_dialogue.py) recomputes the prescribed stage order, question forms and hashes for both directions and both languages. It compares the complete reconstructed public record including those four descriptors. A [negative test](../../../tests/test_grade_stream_dialogue.py) verifies rejection of a mismatched question digest. No score, enrollment rule, original output, weight or task threshold changed. No answer was regenerated for this correction.

| Check | SHA-256 |
|---|---|
| Response release | `84fb2f86363a9424162c07c0041518223b709f14882e9b95a321469ac8841eb8` |
| Original scoring script | `d62456d8911564790143cdead64d579ba564b0f783d756702eb948dd12825056` |
| Scoring script with the roster repair | `1edf4dde55f866a9c0495b602e2d97e162dd3dbd1e53caa22f8f56eba06f7cf6` |
