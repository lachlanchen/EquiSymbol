# Two trained visual memories for the ILM reader

Both files fit [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) at revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. Each supplies 6,553,600 float32 coefficients in ten pairs of matrices, one pair per decoder block from 26 through 35. A matrix pair affects the values written into the attention cache **only at picture positions**.

* [Level](level.safetensors) allows a common contribution across all patches of an image.
* [Detail](detail.safetensors) removes the mean of the projected patch vectors separately for each image. A single-patch image receives no correction. Rounding can leave a small spatial mean when values enter the cache.

One 24 GiB RTX 4090 D ran both fits serially. Each saw 32,768 requests with 56,996 pictures, 11,492,900 visual positions and 589,192 supervised writing decisions. Training used a shared frozen prefix and a typed view for prediction. The reader still needs the 8,767,123,696 inherited parameters. These are experimental updates to one model.

| File | Fit record | Seconds | Peak allocated GiB | SHA-256 of the file |
| --- | --- | ---: | ---: | --- |
| Level | [record](../../../evidence/stream-v1/visual-values/fit-level.json) | 1,809 | 16.34 | `2bda32dcdcfb1b07468462b98fd75ba92aaa1d598805594c2f8e3fd9df8894d8` |
| Detail | [record](../../../evidence/stream-v1/visual-values/fit-detail.json) | 1,813 | 16.34 | `cfe3b850a54b03563ca5e9c1241fb1a63264151244294755e0d289265b850f9d` |

Shared [frozen computation](../../../evidence/stream-v1/ink-prediction/prefix.json) took another 3,915 seconds. [Architecture and study design](../../../evidence/stream-v1/visual-values/protocol.md) · [Analysis](../../../evidence/stream-v1/visual-values/theory.md) · [Reader](../../../equisymbol/visual_dialogue/visual_values.py)

[Level replay](../../../evidence/stream-v1/visual-values/replay-level.json) and [Detail replay](../../../evidence/stream-v1/visual-values/replay-detail.json) restored the final states on one training batch of 26 images. Both satisfied the direct bound at all 8,320 head, layer and image combinations. The largest norm of the mean of the stored value changes was 87.786 for Level and 0.0202 or less for Detail. Both reproduced the unchanged text-only trial. Those checks establish where each update acts. Use the paired answer comparisons to assess quality.

## Paired reading

With a photograph of the question, [the two readers](../../../evidence/stream-v1/visual-values/) gave both answers on 81 and 88 of 256 passages, respectively. Their difference was uncertain. The earlier Ink reader answered both on 100 of the same passages. Chinese-to-English translation fell relative to Original. These measurements use familiar data. Keep the original reader for general conversation.
