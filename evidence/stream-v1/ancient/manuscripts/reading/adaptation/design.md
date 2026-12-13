# Teaching the eye how books change strokes

[Original locations](../../) · [Adding a bank of type](../plan.md) · [Fixed font inventory](../sources.json)

A page detector can recover the position of a sign while the reader fails to give its name. Adding a matching example addresses only the availability of a label. The next question is whether a reader trained on impressions of historical type can find that example more often on other books. Register this change before choosing a font bank or seeing its development or test scores.

## The intervention

Compare two encoders against the **identical packed reference directions**, symbol order, two groups of addresses, stream encoding and dictionary selected in the [font comparison](../comparison.md). Leave the original decision on each source rectangle untouched. At inference both readers see the original page through the same detector. The only development adjustments after the fit are the same seven relative offsets and gap thresholds as for the font bank. Also report the learned features with the earlier offset to expose dependence on the adjustment. Keep every rectangle even when there is no convincing reading.

Initialize the learned reader from the same 908,352-parameter eye. Predict the address directly from the cropped picture. Use a contrastive loss against every unit direction in the **frozen** bank. For a unit query $u$ and bank $v$ with target row $t$, minimize

$$\log\sum_j\exp(40\langle u,v_j\rangle)-40\langle u,v_t\rangle.$$

This loss never predicts a character string. Names connect printed examples to the row index during preparation and can be attached again after the model emits its address. No trainable rows, script model, OCR labels at inference or change of output alphabet. The query, target embedding and return image are distinct objects. The bank is a cost even though its values are frozen.

## Preparation and learning

Use only the 197 training pages of the registered Hán-Nôm corpus. Crop by the original annotated xywh boxes for teaching, verifying extents. Keep every nonempty single-scalar annotation in the bank even if the annotator marked it uncertain. Report exclusions separately. Convert the RGBA crops with the same central view as during recognition. Rehearse type with every font image of an available row from the three added faces. Do not condition the font list on which signs occur in the manuscripts. Preserve only local crops and anonymous tensors. For evaluation, count occurrences of identities present and absent on the training pages separately, with a second split on whether a label actually contributed to the loss. Check for byte-identical central views between the fitting crops and evaluation as a separate diagnostic. These test pages were used in previous comparisons and are a paired regression panel.

Use one terminal state after 8,192 updates, batch 256. Each step draws 128 real impressions and 128 type specimens independently with replacement. Apply the [original spatial, stroke, rule and noise variation](../../../../../../research/train_stream_typebank.py) to all synthetic samples and half of the real samples, leaving the other half close to the original. Use AdamW with betas 0.9 and 0.99, decay 0.02, 400 warmup updates to 0.00018 followed by a cosine decline to 0.000018, gradient norm cap 1. Seed 848118, bfloat16 convolutions, single precision loss and weights. No change to the detector, reference bank, other readers or language model. One 4090 D, at most 16 GiB allocated device and 12 GiB host, two CPUs, no swap, 90 minutes. Each separate CPU replay or data job uses one core, 5 GiB, zero swap and at most 90 minutes. Retain source fingerprints, costs, class support and the anonymized losses. Do not publish individual text, photos, annotations, type specimens or private user material.

## Decision

Bind all 112 page predictions, raw readings with the original offset, tuned readings and selective decisions before any new join with their labels. Check ordered matching, all output addresses and exact crops. Measure the number correctly assigned among **all** 4,822 supplementary positions, both conditional on detector alignment and treating failures as errors. Give normalized character edit rates, including an unknown for every unlabelled position, with the previous procedure on each of the four groups. Use 10,000 paired draws of four groups (PCG64 seed 848118) for the equal-group mean. These intervals describe sensitivity to the four books, with no claim about a population.

Prefer the trained reader only if (i) total supplementary successes increase relative to the chosen font reader, (ii) the mean group character error falls and improves in at least three groups and (iii) the same system satisfies the earlier minimum for an optional display. Retain both sets of results. Automatic display requires the two earlier precision conditions and the earlier minimum on retained successes. If the comparison fails, leave the earlier policy in place. If adaptation helps only on familiar signs, the next change must address generalization to other forms. No claim about pronunciation, meaning or dialogue follows from reading one character.
