# Does the crop answer this particular question?

[Hypothesis](protocol.md) · [Interaction and formal bound](interaction.md) · [Paired results](result.json) · [Recount](recount.json)

On each page we passed each question's chosen detail to the next recipient in a fixed cycle. The page, scale, questions, set of details and their frequencies stayed fixed. The reader saw the original overview, one detail and the recipient's question. We specified this exchange after making the original predictions and before opening the validation answers. A page with one question keeps the same image.

Field changed the rectangle on 2,567 questions and the output packet on 872. Matching the view to its own question improved ANLS.

Variable changed the rectangle on 2,685 questions and the output packet on 958. Matching the view to its own question improved ANLS.

Method | Score | Own (%) | Exchanged (%) | Own gain, points (95% interval) | Wins | Losses | RMS interaction bound (points)
---|---|---:|---:|---:|---:|---:|---:
Field | ANLS | 75.08 | 66.91 | 8.16 (6.61 to 9.71) | 452 | 150 | 5.69
Field | Exact | 69.73 | 59.73 | 10.00 (8.29 to 11.69) | 391 | 111 | 6.05
Variable | ANLS | 75.34 | 66.57 | 8.77 (7.32 to 10.24) | 477 | 156 | 5.75
Variable | Exact | 70.05 | 59.55 | 10.50 (8.77 to 12.26) | 410 | 116 | 6.41

Both methods used the unchanged 8B reader on all 2,801 questions and 500 validation images. Wins and losses count strictly better or worse scores with the original view. Repeated rectangles remained in the assigned cycle. Intervals cover 10,000 whole-image draws with the observed rotations fixed. The [same-page score difference](result.json) also reports a rescaling that includes the chance of drawing the original question as a donor.

A score depending additively on the question and region alone would have zero difference on every page. The last column gives a lower bound on the root mean square residual after subtracting **any** such effects. It follows from the difference of the two assignments and the multiplicity of each region. It can be positive even when a reader systematically picks worse regions. The signed change is needed to judge benefit. The design adapts the idea of [related pictures](https://arxiv.org/abs/1612.00837) to a fixed page. It cannot establish where in the crop the answer came from.

[Fixed rectangles](../reading-field/) · [Variable area](../optimal-view/)
