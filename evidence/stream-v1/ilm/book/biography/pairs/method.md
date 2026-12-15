# Two points from one pictured question

On an unfamiliar [book format](../../address/portable/) an isolated-key model returned no correct heading–date pairs on the small authored sample. An image reader must handle variable-length questions, the order of name components in an index, and a year that moves with the subject. A second error is possible even when both fields can be located. They may be about different subjects.

## Interface

Give one shared visual encoder the entire page and each question in turn. It receives 16 by 16 patches of ink plus ten measurements and two automatic edge distances per image cell. Use the original positions to return pixels. No transcription, PDF fields, person catalogue, phrase matching rule or age parser can enter the score. Cast a question as at most 80 measured cells. Keep blank cells, but suppress their influence as visual matches. A full query can contain Chinese, English or anonymous images. The experiment concerns a book in English.

Let every page position consult the whole question by two cosine comparisons. One compares individual marks. The other compares their local context using shared filters. Keep the visual value of a soft match, its location and strength, and a summary of the question at every position. Question length and layout can vary. No position is explicitly identified as the intended command, given name, surname, heading, or date. Dilated filters over the full page predict addresses for two outputs. The first answers the question. The second locates the complementary field. A request for a date should elicit the year first and the heading second. Asking for the name should reverse the outputs. Preserve an explicit refusal address in each output.

## Comparisons

Use the [verified tuple law](../../../binding/) to compare the independent joint distribution with one where addresses starting on the same automatic row or two refusals receive a finite multiplier. The multiplier is the number of nonempty automatic lines plus one. The same-row bonus is weak evidence, never a constraint. Use both rules at decoding time on both kinds of fitted weights. This separates learning a different distribution from making a different choice on unchanged scores. Hold the backbone, fixed Walsh coordinates, training examples, physical page sequence, optimizer steps and initial weights fixed within each pair. Report the entire model size and the cost of the grouping layer.

First test with synthetic glyphs and variable padding, forward and backward, where any changed source or question can alter the logits. Require valid probabilities, no influence of padded pixels or another question in a batch, wholly omitted and deliberately empty targets handled separately, bona fide abstention, deterministic restored answers and the preservation of unfamiliar original pixels. Use one CPU, up to 3 GiB with no swap and at most five minutes per check.

Training and evaluation on [printed biographies](../) require a successful independent optical check. The camera, data, target projection, questions, exposure counts, thresholds, controls and operating budgets will be bound separately before model training. A failure of optical qualification redirects work to the measured failure. Keep every source and failed trial.
