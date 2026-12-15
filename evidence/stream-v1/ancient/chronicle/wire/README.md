# Correcting a visual address

The [46-byte link](design.md) carries a question position, up to six pictured fields and a stop. The endpoints share the question and edition. The result is an address on those pages. The images and the reading model cost extra.

[Python](../../../../../radial/form_link.py) and the [browser implementation](../../../../../radial/offline/form_link.js) enumerated all 626,240 legal combinations. The digest of the 28,807,040 bytes in order was `95edb5b73709b191cdb3f35e8a995709e059b8d9d8ba75d7e0f18425e2766668` in both implementations. Every clean transmission survived reversal of the six headers at the receiver. Each transmission was also decoded with 79 flipped position bits and one flipped bit in each of seven blocks. No corrected answer changed. These are deterministic checks. There is no assumption that language requests have a uniform distribution.

Separate tests recovered all 320 positions at the radius and all 49 single-bit corruptions of a field. They refused 320 fixed eighty-bit corruptions and 147 two-bit field corruptions. Invalid lists with valid individual keys also failed. The [lower bound](design.md) is for independently corrected, binary, equal-distance **fields**. An uncoded whole index takes less space. The guarantee is local to each field. Two flipped bits landing together can already trigger refusal.

The [receipt](result.json) binds both runtimes, the independent loops, Node version and the digest. On one CPU the Python run took 3.410 seconds and the Node process took 0.539 seconds. Both repeatedly use the same address within a block of lists, and both cache position decoding. This is an exhaustive channel check, not a measurement of time to answer a question. No model, catalogue or held case was needed.

From the repository root, run `python -m pytest tests/test_form_link.py` or `node research/verify_form_link.cjs`. To regenerate the full receipt in a fresh checkout with Node available, move the old receipt aside and run `taskset -c 8 python -m research.verify_form_link bf37c262de83b8acd134e0fe10ab3ee0d3f00b7f7547b42199b0f722a37b880c`. Choose an available core.
