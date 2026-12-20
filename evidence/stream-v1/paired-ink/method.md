# One address for a drawing and its caption

[Design and acceptance criteria](protocol.md) · [Selection](sources.json) · [Page review](review.json)

## Read the question

A picture of a question becomes a sequence of small ink patches. In this comparison we know the boundaries of the letters in the question. The boundaries of all drawings and labels on the photographed page are unknown. The old drawing reader and the new head both see the original sequence of question images. Neither sees the requested answer or any text entered at the keyboard. A typed question is printed first.

Normalize each mark to a 16 by 16 square with the existing [ink transform](../../../radial/stream_drawing.py). Use 64 features per cell, three residual convolutions with dilations 1, 2 and 4, then a 48-unit gated recurrent layer shared between the two reading directions. Read the mean and maximum of the resulting 96 features to predict

* whether to use the original named drawing reader or a place in the vertical column, counted from the top (1, 2 or 3) or bottom (1 or 2)
* the units requested, among a drawing, the original caption, a transcription, or a drawing paired with one of the two caption forms
* the probability *r* that the requested order reverses the order of mention.

The [new layer](../../../equisymbol/visual_dialogue/caption_order.py) estimates one distribution *d* over positions associated with the drawing, and a separate distribution *c* for each kind of caption. For a mixed request compute the probability of the drawing preceding the caption by summing

> *c*ⱼ × (sum of *d*ᵢ for *i* < *j* + ½ *d*ⱼ)

over *j*. Call this probability *F*. The probability of drawing first is (1 − *r*)*F* + *r*(1 − *F*), conditional on the chosen pair of units. A forward and backward sum replaces a matrix of all possible pairs of positions. The positions are latent, so an attention peak alone cannot establish how the reader parsed a phrase.

Take the most probable scope, then the most probable of the seven ordered outputs, with ties in implementation order. The previous reader resolves names and repetitions as before. The positional choice counts actual detected entries. A unit absent from the selected row makes the request unresolved. An empty address sequence can be valid on a page with an absent named script. A failed camera cannot earn that credit. Copy from the original upright page. Editable type comes from the class image of the frozen optical reader. Read its output glyphs against independent type only after writing them. Retain addresses, question probabilities, all emitted streams and stops.

## Data and fit

The [training generator](../../../research/paired_ink/lessons.py) makes 49,152 distinct instructions. These are constructed exercises about operations, with no page answers. A quarter of the mixed exercises in expectation reverse the order of mention. Render in the old lettering or ordinary Noto sans or serif. Compare the folded letters and numbers of every whole question with the [evaluation panel](../../../research/paired_ink/questions.py). A collision invalidates the fit. The exercise and evaluation designers know the task vocabulary. Short phrases and individual words can overlap.

Fit ten passes with AdamW, batches of 128, peak rate 0.002, 192 warmup updates, cosine decay to 0.0002, weight decay 0.01, global gradient clipping at one. Minimize the mean negative log probabilities of the scope and ordered units plus 0.25 times the mean binary log loss on reversal for mixed requests. Use seed 1200376. Take the last update. Do not inspect a test outcome for model selection.

## What changes when the question changes?

For the eight specified pairs per new page, hold the subject, words for the units and font fixed. Reverse the two clauses. All eight combinations of language, caption medium and addressing method occur on each page.

In a separate diagnostic keep both mentions and their order fixed. Change only *before* to *after* in English or 之前 to 之后 in Chinese. Ask four pairs on each page, crossed by language and caption medium. These 256 pairs use positional requests. Report both orders correct and whether the output order changes. Keep them outside the primary decision. The earlier 64-page retest uses its original font and questions throughout.
