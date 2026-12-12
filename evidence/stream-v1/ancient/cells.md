# A local model of movable type

On the 24 [inspection pages](diagnosis.json), the frozen camera identified vertical type on 20 but made 6,892 edits on 6,812 normalized characters. Lifting the old horizontal path into regularly spaced vertical slots can mistake the ruling for ink, lose a column at the gutter or split a column of marginal notes. Preserve these outputs.

## Intervention

Learn an image-to-cell layer from **rendered layout only**. The cell network predicts centres and extents across the page. Supervision comes from independently composed columns, mixing sizes, paper and ruling, randomly omitting segments and adding small notes. Draw the alphabet from the current reader and local fonts. No AncientDoc image, title, string or label enters optimization. Fix the final of 6,144 steps with eight training fragments per step at seed 20270102, AdamW with cosine decay. Retain at most 180,000 trainable coefficients in this addition. Keep the 22,528-letter readout and language model frozen. No storage of question-to-answer rules. Thresholds and image scale are implementation choices to check on development, never on the held books. Use segmentation and order from image evidence alone. Read actual crops through the existing glyph network and present its proposed spelling alongside the visible stream. Retain the boundaries even for doubtful readings.

## Selection and evaluation

Run only local CPU work at low priority, capped at one core and 5 GiB, no GPU, no swap and at most 90 minutes for each unit. Before scoring on the held sample, freeze the implemented policies including routing, scale, per-cell decoding, thresholds and all assets. Use the smallest development book-weighted normalized CER to choose the policy, breaking exact ties in favour of the old model then the faster method. New selection requires a gain of at least five percentage points on development. Report the inspection score as tuned. If the new model fails, keep the old one and identify why. A transfer claim follows the [original test rule](plan.md). No historical training-use claim. Further experiments need a new registered intervention or different material.
