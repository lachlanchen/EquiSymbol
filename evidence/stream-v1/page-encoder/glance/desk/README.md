# Can the reader return a mark with no character code?

The passage reader picks one interval of a page. A word that happens to be printed in an unfamiliar script can travel through the same path as a Latin letter. The selection may be wrong. The original colour, shape, order and resolution of the selected cells are preserved.

With the local studio running through [the passage entry point](../../../../../radial/stream_passage.py), open [the English desk](http://127.0.0.1:8180/excerpt?lang=en) or [the Chinese desk](http://127.0.0.1:8180/excerpt?lang=zh). Select a cell, replace it with an image and read the passage again. The editable intermediate result can be downloaded as a sheet, as individual images or as a reversible symbol packet. The text view appears only when a reading is attached to every selected cell. Restoring the pixels alone never restores the spelling.

## Two short stories

Who put the first photograph in the album? In [the original English passage](en-initial.png) Tom did. In [the edited passage](en-swapped.png) Lee did. The reader selected the correct name each time. Both names were at positions 56 through 58, counting from zero. [Interchanging the first two letters](en-reordered.png) made the reply read *oTm*. The model kept the same location. Picking a name after a swap does not show that the reader knows the name or the agent of the action.

In [Chinese](zh-initial.png) the reply to 谁把第一张照片放进了相册？ was just 小. [Exchanging the two names](zh-swapped.png) returned the same incomplete character sequence. Replacing that cell with [a coloured drawing](zh-edited.png) returned the drawing without a guessed text label. In [the English replacement](en-edited.png), the reader moved to “Back at school”. Both trials used the unchanged reader. A raster of the entire passage first passes through the [camera](zh-photo.png). The resulting cuts can differ from the typed version, as [the English raster](en-photo.png) illustrates.

[Browser record](browser.json) · [Narrow display](narrow.png) · [Test design](plan.md)

## Separating conversion from question answering

The first 32 English and 32 Chinese requests in the [additional comparison](../) passed the size and token checks. None was skipped. Each of 27,574 question and passage cells survived all seven routes. Typed text, single UTF-8 bytes, native tokens, Qwen tokens, cell frames, the script-free sheet and the reversible packet all reproduced the same source and answer pixels and the same interval on **64 of 64** requests. Cached and fresh page measurements agreed throughout. Only **10 of 64** intervals exactly answered the question, ten in English and zero in Chinese. This is a technical replay on existing articles. Both tokenizers provide byte boundaries only.

On each passage we replaced the first selected cell with the same coloured mark and ran the model again. The full address was unchanged in 27 cases. The new interval contained the mark in 35 cases and excluded it in 29. All 35 inclusions preserved the original drawing. Restoring the original cell restored all 64 answers. The [transport record](transport.json) covers 576 requests including the two edits per article. The first verification process rejected an unset CPU affinity. The second passed a tuple directly to the JSON array validator. Converting the tokenizer output to a list and pinning the verifier to one core resolved both errors.

Median times for the typed requests were 16.05 ms for preparing the inputs, 4.19 ms for reading and 11.17 ms for exports. The corresponding times starting with a reversible packet were 20.04, 3.88 and 10.88 ms. These separate medians exclude the browser and network. The [model speed measurements](../native.md) exclude input and export work.
