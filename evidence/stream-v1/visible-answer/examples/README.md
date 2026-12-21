# What the reader quotes

[Original questions](../../print-reading/single.md) · [Selection plan](../controls.md) · [Model and command](../../../../models/glyph-stream/visible-answer/) · [Replay](replay.json)

A confident choice of where to look can still deliver the wrong answer. On the shelf question the photo-only writer gave `18×3-7=53`. The layer placed **99.98%** of its interval probability on the last two digits. Those pixels reproduce the writer's mistake. Three shelves of eighteen books, less seven, leave **47**. Reading a better view had already changed the result to 47 before the quotation step.

These are all six planned illustrations, including repeated answers. The examples use a previously published Qwen3-VL-2B-Instruct writer with a local update. The bus and shelf questions did not enter training for the quotation layer. They are demonstrations, separate from the main test.

| Question | Input to writer | Original | Selected cells [start, stop) | Pixels | Interval probability |
| --- | --- | --- | ---: | --- | ---: |
| Buses | Typed | [Reply](../../print-reading/single/1/typed/answer.png) | [50, 53) | [![125](1/typed/answer.png)](1/typed/answer.eqg) | 0.999980 |
| Buses | Second print, Photo | [Reply](../../print-reading/single/1/altered-photo/answer.png) | [89, 92) | [![125](1/altered-photo/answer.png)](1/altered-photo/answer.eqg) | 0.998331 |
| Buses | Second print, Choice | [Reply](../../print-reading/single/1/altered-choice/answer.png) | [50, 53) | [![125](1/altered-choice/answer.png)](1/altered-choice/answer.eqg) | 0.999980 |
| Shelves | Typed | [Reply](../../print-reading/single/2/typed/answer.png) | [64, 66) | [![47](2/typed/answer.png)](2/typed/answer.eqg) | 0.990908 |
| Shelves | Second print, Photo | [Reply](../../print-reading/single/2/altered-photo/answer.png) | [7, 9) | [![53](2/altered-photo/answer.png)](2/altered-photo/answer.eqg) | 0.999788 |
| Shelves | Second print, Choice | [Reply](../../print-reading/single/2/altered-choice/answer.png) | [64, 66) | [![47](2/altered-choice/answer.png)](2/altered-choice/answer.eqg) | 0.990908 |

Each invocation of the [public command](../../../../equisymbol/short_answer.py) ran in a fresh process pinned to one CPU core. Wall times were 1.20–1.90 s including startup. The measured call inside the command took 2.19–4.07 ms, including packing the selected interval. These times exclude the writer. All original stops were complete. Each selected packet decoded to exactly the original cells at the two reported offsets and matched its accompanying preview.

To check these examples from the repository root, choose a new output folder.

```sh
python -m research.visible_answer.examples \
  2dd9e3076754430a704d52157a26322102f1d98c056168c4bc53a9f83baf7cd4 \
  3047b09c75436070100f41094b5affcdeea8e572d9ed0dcaada1361fc13d2be2 new-quotes
```

Times and process identifiers vary. Compare endpoints, pixels and packet digests in the two replay records.
