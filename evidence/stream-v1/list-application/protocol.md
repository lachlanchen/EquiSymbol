# Read lists on a local page

The [new choice of answer size](../reading-lists/) improved list recovery on a GPU. Check the implementation a person can run on one CPU core. Ask a question once and deliver both decisions from its visual evidence. The order in the document, the original cut, the proposed glyphs and the choice of words must survive the path to the user.

## Material and checks

Use the first 32 entries with both pictures in each collection of [the original page order](../answer-sets/pictures.json). The four collections are basic and extension in English, search and zhidao in Chinese. No selection by answer, length, correctness or sign of the comparison. Feed each pair of original pictures, the same degraded pictures and the typed version. Keep failures. Compare each return under Parts and Mode with the [recorded GPU pass](../reading-lists/read.json) on the same input, in the same order. Use interval addresses and digests of both the original and proposed glyph streams. Compare list sizes and complete lists separately. Report the first departure if any.

On every return verify that each quoted strip cuts the original at its claimed position, that the rendered output yields the emitted strip, and that the saved packet decodes without corrections. Require this for both decisions. Test a fresh invocation on the first usable record in each collection. Include the first typed record in each in a check against input by token addresses and anonymous glyphs, where available. Check that opening the saved offline view works without the reader. Keep individual cases private.

Support the utility on that CPU installation if the complete quoted records agree on at least 99% of cases separately by view and rule, all accepted quotations pass the provenance checks and all command-line checks reproduce. Give no assurance on other data, other computers or other scripts from this test. Report whether the rules genuinely differ. In case of failure expose the disagreement, preserve the GPU evidence and withhold a supported release. No parameters change.

Use one core with up to 11 GiB, no swap, no GPU, at most two hours, at most 1 GiB new storage. Checks of the offline result in a desktop and a narrow browser can follow sequentially. No new human grading and no use of the answers to change the model.
