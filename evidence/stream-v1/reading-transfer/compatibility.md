# Carrying the camera across an update to the reader

An image of a line is compared with visual directions computed from a frozen reading model. Updating the scores of answer regions changes the digest of that model even if every direction remains the same. The camera originally required the digest of the complete parent state. It therefore rejects even a change confined to the length prior.

The [transfer loader](../../../equisymbol/continuation_camera.py) verifies the original camera, the original reader and the independently supplied digest of the continued model. It checks that the camera names the original reader. It then compares all the tensors outside the trained selection layers by name, shape, type and value. Only the late fusion, selection blocks, end scores and length prior can differ. The optical encoder comes from the same fixed checkpoint. The loader builds the reference directions with the continued model and retains both identities for inspection.

[Tests](../../../tests/test_continuation_camera.py) change the length prior in a full disposable reader, compare its directions with those of the parent and check the recovered answer with and without the measurement table. A change to the encoder, a different training parent and an incorrect table digest each stop the load. This is a compatibility condition. Answer quality is measured separately.
