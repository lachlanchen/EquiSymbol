# How the image pairs are recovered

[Protocol](protocol.md) · [Source eligibility](../reading-confirmation/exposure.json) · [Illustration layout](../../../radial/stream_dialogue_binding.py)

The 256 passages in the protocol are the retained passages after the earlier exposure screen. The earlier source list contains 288 candidates. Use only retained IDs and preserve their original questions. Apply the normalized occurrence rule even to overlapping repeats.

On the historical pages, the second layout rotates all the drawings by one place. It is a transposition only on pages with two drawings. Take the first changed cell in reading order on each page and its replacement at the same position. Verify that these are original drawing cells in the cycle. Render the two, skip blank or visually identical pairs as planned, and swap just these two in the new experiment. Use bit zero of the paragraph rank digest to assign the first drawing in *reading* order. The questions retain their original order. This clarification follows inspection of the source format and precedes eligibility counting and reader runs.
