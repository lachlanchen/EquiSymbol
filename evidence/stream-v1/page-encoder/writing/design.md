# Writing an answer as a sequence of pictures

The [page restorer](../method.md) has to fill holes supplied to it. A reader who returns one extract cannot explain a picture and include an earlier sign in the middle of that explanation. This experiment tests a conditional image generator. It determines both the number and the positions of the images in its answer. Retain the earlier [native language model](../../assistant/) and pictured dialogue system for comparison. No teacher or language weights from Qwen participate in this fit.

## What crosses the interface

The reader receives a 128-component optical measurement, a 16 × 16 ink plane and a structural role. Ordinary text is imaged before entering. Earlier and later turns are separated by markers. Handwritten or book images need no digital name. Each group of four positions enters the same bidirectional page reader, then splits into separate states. Start with its authenticated terminal parameters. Add eight causal layers of width 384. Four attend to the page, sharing keys and values.

One learned decision can draw, lift a strip of the source, start a lookup, separate its two fields, or end the reply. For a lift, learn the first position and the conditional last position in the same uninterrupted field. Return every original cell between them. For a drawing, commit to a 16 × 16 eight-bit ink image. An independent interpreter may propose a name *after* this write. The next decision has access to the width, first stamp, mean stamp and last stamp of the committed image or strip. It sees neither a reading nor a copy address. A single mark has the same feedback whichever way it was made. Long strips with the same summary can collide. Retain all their images in the actual answer.

## Training sample and cost

Use [all eleven collections](index.json) under the [original action rule](actions.md) and the separate [illustrated training split](illustrations/source.md). Keep requests with up to 4,096 input cells and 2,048 response actions, inclusive of structural positions. Exclude a whole pair outside these limits and count it. Use unmodified development content for monitoring only. Fix the plan before using fitted page weights here.

Build successive layers of batches, in priority order.

1. Every fitting pair once, including the book illustrations.
2. Three more passes on spans, four on transduction, seven on illustrations and one each on passages, shelves, pictures and scholarly material.
3. Another full pass.
4. The same reinforcement as in the second layer.
5. Another full pass.

Select the longest whole prefix projected to fit 7.5 hours by the two-board timing trial, then shuffle its batches together. If even the first layer exceeds budget, take a recorded shuffled prefix of the first layer. Within a layer group by input and action capacities and by illustrated or ordinary origin. Give each optimizer step two equal microbatches. For a tail with an odd count, fill the last physical slot with a repeated row whose entire target is masked. All counts exclude padding. Do not boost a task in response to a validation score. Report coverage by source and layer.

Use one and then two RTX 4090 D cards for the timing check. Reset all probe updates. Time shuffled real batches after warm-up, include representative extremes separately for memory, and measure one-card accumulation with the same logical batch. Retain the public hardware limits and objective when changing microbatch size for memory. Cap GPU memory at 19 GiB per board, host memory at 18 GiB, CPU time at two cores, swap at zero. Allow 30 minutes for checks and 10 hours for the single training service including input checks, development and restart files. Use the terminal fit only. Reserve the remainder for testing and delivery.

## Objective

Give each unpadded action unit weight. Use natural-log cross entropy on the decision, doubling the weight of lookup and separator events. A lift pays both address losses. For a drawing, charge the three symbol digit losses through the actual rounded image and add 24 times mean squared pixel error on ink in [0, 1]. Keep the naming network frozen, with a straight-through derivative at rounding. It can shape the learned strokes, so correct digital recovery alone cannot establish human readability. Perturb 13% of previous teacher drawings during training, making a fifth of the disturbed cases white and attenuating the others with 12% pixel dropout. Leave all lifted evidence intact. Use the ten training faces, their measured variations and the reversible type alphabet. Reference drawings use the first training face where available.

Use AdamW with betas 0.9 and 0.95, norm clipping at one and 0.08 decay on matrices. Warm up over the first 3% of updates and decay by cosine to 8% of peak. Peak rates are 0.00010 for the page encoder, 0.00008 for the paint head and 0.00050 for the new decoder. Fix the seed at 8122952. Evaluate teacher-forced prediction on a fixed subset from every ordinary collection. Preserve all committed actions and stops on separate free runs. Take the best available existing route as the public default unless free performance supports replacing it.

## Criteria for use

First require verified weight lineage, a complete run, finite training, equivalent cached and full-prefix prediction on fixed inputs, and lossless export and re-entry of unlabelled images. No optional name may be needed for a subsequent stroke. Intervene on the ink and check the actual next decision. Compare intact, visually changed and absent evidence, including original illustrations. Assess quotation, bilingual reading, translation, arithmetic, books and free explanations separately, using original stops and actual pixels. Ground claims in held questions with measured exposure, limits on supported scripts and the full parameter count. An improved next-action score gives no credit on these tasks. Retain a failed fit and its examples if these checks do not support a replacement.
