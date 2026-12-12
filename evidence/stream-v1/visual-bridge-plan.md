# Where can a second visual model help?

The [camera](optics/README.md) identified 10,166 of 13,701 historical images and read the complete wording of 472 of 717 printed lines. On an early language checkpoint the [first EVOBC browser example](pixels/check.json) had 取 first and the intended 㕢 second. We want to correct more such readings while retaining a standalone model. We will distinguish three experiments. The from-scratch corpus fit, assistant data, matched pointer trial and frozen camera retain their original conditions and remain free of Qwen supervision.

## 1. A glyph boundary for both languages and machines

Give every native action an injective visible spelling. Use actual glyphs when a symbol contains complete Unicode and separate byte marks for unmatched pieces of UTF-8. Reserve a disjoint namespace for internal control marks. Both a keyboard and the camera produce the same canonical surface. Test an output layer that predicts an orthogonal field directly from the decoder state. The inverse recovers the distribution over visual actions. Decode the selected glyphs back to bytes, then to the destination tokenizer. Preserve both generated and retokenized sequences.

Keep parameter count, storage and optical gains distinct. In exact arithmetic an orthogonal change of coordinates has no language advantage on its own. Test all individual native actions including controls, all ordinary Qwen spellings and the transcode of mixed-language strings. Test collisions, partial UTF-8, literal special-token text, correction radius and edits on both sides. Compare actual logits, decisions, output PNGs, memory and wall time against the direct factorization. Report disagreements, including ties. Keep the ordinary compact implementation available. Exposing a glyph interface must not grant permission to inject a control message.

## 2. Improve the small reader during training

Use the existing [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) visual encoder at the [verified revision](../multimodal/assets.json). It can supply fixed visual targets from training pixels without generating an answer or reading the dataset's label. Compare the same student trained with ordinary image labels, with aligned visual targets and with identity-shuffled targets. Hold original student architecture, data order, exposure, augmentation and computation as close as possible. Discard auxiliary projections and teacher at deployment. Reserve an independent source for transfer before running the comparison. Keep reused evaluation panels descriptive. Count the cost of extracting the targets.

This use is related to [character-level visual distillation](https://openaccess.thecvf.com/content/ICCV2023/html/Guan_Self-Supervised_Character-to-Character_Distillation_for_Text_Recognition_ICCV_2023_paper.html). The [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631) describes its visual backbone. An improvement over the plain model without an advantage over the shuffled control would leave the source of the change unresolved.

## 3. Assistance at inference

Keep the independent compact route available without any third-party model files. Offer an explicit second setting using the existing larger model with visual evidence from the image and glyph stream. Expose both tokenizer boundaries, the actual camera reading, empirical outputs and the identity of the generator. A response requiring the larger model belongs to the assisted system. Report its full model size, compute and latency. Compare with the larger model by itself. Keep generated answers separate from retrieved evidence. No outside API is necessary.

Specific training, control, resource and selection rules will be recorded before each comparison. Do not replace earlier successes or failures, change the active corpus trajectory, or run another GPU owner alongside it.
