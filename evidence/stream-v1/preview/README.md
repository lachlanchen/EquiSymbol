# What a billion tokens buys

At step 8,192, the model had seen 1,073,741,824 next-token targets. It could continue a line in either language. It could also repeat a sentence or give a false definition. The [third input](prefix-3.png) began “The word telephone comes from”. Its continuation began “the Greek word telephone”. The model had no reference access or dialogue training. Each reply ran to the 32-token limit. [Every original input, prediction and score](result.json) is retained.

The [test](../preview-plan.md) used the same learned front end that handles uncropped documents. These four constructed lines are much simpler than full pages. The reader recovered all four without correction. For each image, four additional calls used the inferred transcript, its Unicode code points, its model symbol sequence and its balanced binary spelling. The raw continuations, scores and stops were identical in all 16 replays. The [full-page reader](../forms/README.md) faces more difficult segmentation.

The language model has 79,524,480 parameters. The complete model for this test includes 6,694,367 additional parameters for perception. We compared an implementation that expands the rare rows to 640 coordinates with one that multiplies in the smaller space, including the input side. Across 157 observed positions (2,572,288 scores), the largest absolute discrepancy was 0.00000954 in logit and 0.00000120 in probability. No winner or subsequent free generation changed. Slower or faster service does not by itself change the trained capacity.

[Replay](../../../research/check_stream_preview.py) requires the workstation's early checkpoint and historical inventory. [Read the model](../../../radial/ink_model.py) and [decoder](../../../radial/stream_decoding.py). The model ID, code, fonts, references and timings are bound in the retained record.

## Local Studio

[![Actual local screen. The line about the history of writing continues, then repeats.](studio.png)](browser.json)

This screen shows the fourth constructed image at step 8,192. The training percentage at the foot of the page refers to the separate, continuing run. The two counts can differ. The box on the left comes from the model's input layer. The right panel is the raw continuation. The interface permits a UTF-8 formatting constraint on the wire, keeps the unconstrained winner at every step and records whether decoding reached a natural stop. The Library view displays source records directly. It plays no part in these continuations.

The [browser test](../../../research/replay_stream_studio.py) ran all four images through the visible interface. On the first example it exported the balanced stream, inverted three bits in every word, imported the file and ran again. It also typed the first line, then replaced its IDs with the IDs of the second line. All seven generations matched the separate local run for their respective inputs, including every log probability. The initial browser check exposed a race when two images were selected in quick succession. Studio now disables generation as soon as an example is selected. The final check requires a live picture and nonempty detections for every image run. [Results](browser.json)

With the [model assets](model.json) installed, run `python -m radial.stream_studio --preview` from the repository root and open [Studio](http://127.0.0.1:8180/) **on the same machine**. The server uses a loopback socket, a CPU decoder and one inference slot. Images and text stay in memory. Exporting a result writes a file explicitly. The source collection and these research weights depend on private and restricted materials. A checkout by itself cannot restore them. The [smaller public model](https://lachlan.lazying.art/EquiSymbol/chat/) runs on a visitor's device.
