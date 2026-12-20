# Reading a printed question as a stream of marks

[Starting reader](../visual-dialogue/) · [Optical layer](../optics/) · [Why compare the two readings?](../visual-retention/) · [Original line module](../../../radial/glyph_line.py)

The prediction reader answered 139 of 250 Chinese arithmetic requests in the requested format from the keyboard and 19 from the picture. For science choices the ordering was reversed. Adding a transcription everywhere could lose the advantage of actually seeing the page. Can a small visual layer decide how to present unfamiliar print before the first answer?

## A single operation on a photograph

The user can type, enter tokens or edit the original stream without a picture. This study concerns a picture of a question, presented without a separate reference page. Compare four ways to read exactly the same photograph.

* **Photo** uses the original visual prompt.
* **Marks** uses the laboratory's existing optical network. It estimates orientation, lines, order and character runs, keeps the original and gives its reading as an anonymous, editable glyph sequence to the ordinary lexical input. Include its mistakes. There is no reference spelling available to prediction.
* **Together** keeps both the visual prompt and the optical reading, with the same neutral instruction on every presentation. The two readings may disagree.
* **Choice** learns which one of the three to use from the image and the optical estimates. Fit it to measured success on separate training questions. Make the decision before language inference. There is no access to any answer, later state, task identifier, file name or dataset name at deployment. If the optical route cannot supply a safe and bounded reading, use the original photo and report the fallback.

Retain the original picture and physical cuts. Record which spans support the reading, including the line breaks made by the eye. Uncertain associations do not identify a code with certainty. Input supplied as a picture carries no hidden transcription. Keep the frozen Qwen3-VL-2B-Instruct with the earlier prediction update for every comparison. All generation is free through the same EquiSymbol glyph path. Count a cap, unreadable reply or absent answer as a failure. Never cut a reply to improve its score.

## Material

Draw 256 problems each from the official tests of [GSM8K](https://github.com/openai/grade-school-math), [Ape210K](https://github.com/Chenny0808/ape210k) and [ARC Easy](https://huggingface.co/datasets/allenai/ai2_arc). Use questions only to choose rows, except to require a numerical reference with a verifiable operation for Ape and a valid single answer for science. Screen against the training material, the earlier bilingual maths panel and previously enrolled questions. Make selections and exclusions reproducible before fitting. Report shortfalls. Require 128 separate eligible stems per collection. Preserve school grade and publisher where available. Public benchmark exposure in pretraining cannot be ruled out.

Cross an ordinary print with a second typeface, tilt, uneven lighting and compression. These are two rendered views per problem. They test reading print under controlled changes. They do not substitute for naturally photographed pages or handwriting. Keep natural spacing, including the optical model's own line breaks. Give the original typed question separately as an information control. Measure how precisely the eye retains the visible writing as well as what the language model does with it. Repeat on the earlier MGSM and ARC Challenge photographs and all pictured instruction-following questions available in the original retention comparison. Report these as repeated evidence.

## Decision

Require the correct final number on its own last line for arithmetic and the exact label alone for science. Also report arithmetic answers preceded by working, initial labels and less strict numerical agreement. None of these checks verifies a derivation. On the new panel require the correct complete answer on **both prints**. Compare within stem with 10,000 paired bootstrap draws, NumPy PCG64 seed 1200388. Report individual rates, both-print rates, gains, losses, simultaneous successes, refusals, optical errors and stopping for all arms. Report time spent opening the picture, estimating marks, deciding and writing the answer.

An improved general print mode needs a positive lower 95% confidence limit over Photo on both new arithmetic collections, at most two percentage points lost on new science and at most two points lost on each of the repeated collections. For a claim about learning to choose also require positive lower limits over every fixed reading in an equally weighted average of the three new collections. If only an arithmetic gain survives, offer an explicit experimental mode with its losses in view. If the main comparison fails, preserve the original reader. Never change the default on this test alone. Charge the cost of optical analysis and all weights it needs. Time individual requests on a fixed subset before making a speed claim.

Commit the remaining source filters, training rule and thresholds before inspecting responses. Bind every answer before joining evaluation references. Use one CPU, no swap, at most 8 GiB and 90 minutes per CPU stage, 20 GiB host and 19 GiB allocated on a single RTX 4090 D for at most four hours per GPU stage. Keep raw materials and answer wording private. Release code, provenance, aggregate evidence and public demonstrations separately.
