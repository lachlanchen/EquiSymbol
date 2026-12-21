# How the illustrated reader works

[Question panel](protocol.md) · [Photographs](../../../research/pictured_catalogue/sources.py) · [Reader](../../../equisymbol/visual_dialogue/pictured_catalogue.py) · [Certificate](bounds.md) · [Second calculation](../../../research/pictured_catalogue/audit.py)

One request is a picture. The camera separates proposed marks and stores their coordinates and the remaining paper. Putting those parts back together must recover every RGB value. The decoder sees the reassembled picture. This keeps letter shapes the camera might otherwise discard. It does not establish that the proposed cuts are correct.

## Complete names

The fixed question after the picture reads

> Read the request in the picture. Which one Chinese character is the request about? Copy that character exactly. Answer with just that single character.

Retain every illustrated single Han heading in the fit edition. A name may be one vocabulary address, a sequence of partial character bytes or several complete units. No picture recognition labels or page rectangles are supplied to the decoder. Each extension first paints the model's address on the physical stream. The recovered address drives the next forward pass. To count, the concatenated bytes must exactly equal the heading and the next action must be one of the two end events. Return the most probable **observed stopped path** for the heading selected by summed mass. These two maxima need not agree. The witness establishes how to write the name. The guarantee concerns which name wins.

Use the full [registered](protocol.md) integer law and a shared denominator for every observed path. A live history can still contribute its entire mass to any name with a compatible prefix. Add that allowance separately to each rival. Do not add it to the incumbent's lower bound. A strict win against every rival ends the calculation. Also record the coarser certificate allowing every live history to contribute to the same rival, and whether the perturbation bound holds. An unresolved result is eligible for scoring with its actual response. There is no silent retry.

The comparison uses the first eight visual decisions of the unconstrained reader, stopping early on an end event. The two readers share identical logits on common histories. The archive keeps every original logit, including addresses that cannot continue a valid name.

## Order

The shared visual prefix is computed once. Four further suffixes begin with

> Read the request in the picture. The reader wants the historical forms of a Chinese character. Which order does the reader ask for?

The first presentation lists

> A. From the oldest form to the newest form.
>
> B. From the newest form to the oldest form.

The second exchanges the letters. The third reverses the order of the two complete lines in the first. The fourth reverses it in the second. Each ends with “Answer with just the letter of the correct option.” For each presentation measure the older-first logit minus the newer-first logit. “Single” uses the first difference. “Crossed” uses the arithmetic mean over the four. A negative number requests reverse order. Logits for the corresponding single letters are taken without normalising over the alternatives. The model's free first marks are also recorded.

## Opening the edition

The exact visible title addresses a page. The retained caption network sees one strip by each row, thresholds a presence score at zero, and sorts the surviving rows by its order score in the requested direction. The output alphabet for these decisions contains the actual rectangles on this page and an end event. The reader emits, receives and checks each original glyph against the page. This preserves both visual identity and a link back to the edition. Several drawings on one printed row remain together. The hidden-caption control uses the same table with the caption pixels removed. The reader never gets a supplied correct title.

| Name of condition | Heading | Order |
|---|---|---|
| greedy | Free | Single |
| pooled | Pooled | Single |
| crossed | Free | Crossed |
| both | Pooled | Crossed |

The comparison includes **every** question, including an unread name, a missed direction, an unprintable page and an empty output. An exact response has the right heading, the complete original marks in edition order or its reverse as requested, and a stop. The primary outcome is the conjunction of four exact responses. Compute differences on the same families, then on equally weighted wording groups. Each cohort and sampling unit starts a new PCG64 stream with seed 1200416. All contrasts share 10,000 index vectors within a stream. The centre is the observed mean and the limits are linearly interpolated percentiles. The comparison with an earlier, smaller reader changes several factors together. Generalisation to new wording is assessed on the second panel only.

## What can be checked

* The source projection contains a random-looking image digest, its PNG digest and an opaque identifier. Run in identifier order. Keep the reference ledger separately. Use the [original 8B checkpoint](../reading-field/source.json), without an adaptation, the [retained caption reader](../illustrated-order/fit.json) and the [reference edition](../shelf/fit.json). The book itself must be available locally.
* Archive each logit vector as the high 16 bits of its binary32 values if all low halves are zero. Otherwise keep every bit. The second calculation represents live histories with a heap and sums slack over adjacent UTF-8 intervals using one fixed denominator. Compare the entire numerical certificate with the first calculation. Repaint and compare the actual stopped streams and reconstruct both orders and the obscured controls before opening reference keys.
* The clock includes processing the input and keeping evidence. One measurement covers both heading decisions, all order presentations, both caption conditions and every reply. Distinguish these costs from normal use. Physical board counters include other activity. Time the single, complete visual reader separately from comparative generation.
