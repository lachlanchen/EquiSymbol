# A faster route from the photograph to the reader

[Protocol](protocol.md) · [Training images used for the installation check](trial.json) · [Measurements](result.json) · [Recount](audit.json) · [Camera implementation](../../../equisymbol/camera_device.py)

For a photograph on a workstation where the language model already uses the GPU, add `--fast-camera` to the reader command. Use Photo with `--model public` or `--model page`. For example, to open a page and ask a typed question, run the following from an [installed checkout](../../../READING.md). Supply a page image of your own and a new output directory.

```sh
python -m equisymbol.reading --device 0 --model page --replay --fast-camera \
  --page sheet.jpg --text "What is the heading?" --out page-answer
```

The same line reader runs on the graphics card. The host still opens the file, prepares lines, identifies boundaries, searches possible readings and preserves the original marks. Keep the CPU camera for other devices and for the optional learned choice of view.

## The same cuts on 852 images

| Source | Photographs | Mark positions | CPU (s) | GPU (s) |
| --- | ---: | ---: | ---: | ---: |
| English arithmetic | 256 | 79,662 | 73.33 | 20.93 |
| Chinese arithmetic | 256 | 17,469 | 27.95 | 8.64 |
| School science | 256 | 61,923 | 88.00 | 21.34 |
| Large receipts | 84 | 51,714 | 153.20 | 71.44 |
| All | 852 | 210,768 | 342.48 | 122.35 |

For each photograph the decoded pixels and image samples, line geometry, positions, cuts and proposed glyphs agreed exactly. The maximum change in a character confidence was 0.001983 or less. The 768 photographs of [printed questions](../print-transfer/) also produced identical choices and requests under the selector. We did not retest its answer accuracy. The 84 [large scans](../reader-access/resolution-result.md) are SROIE training receipts used as attached pages. These timing rows exclude generating the answer.

## Complete answers on one RTX 4090 D

We took both prints of the first four questions per collection, 24 images in all. After a warm-up, three paired passes alternated the devices and processed each request from the image bytes through a complete reply in memory. No prepared images, optical decisions or answers were reused. Both arms used the same GPU for the writer.

| Device for the optical network | Pass 1 (s) | Pass 2 (s) | Pass 3 (s) | Median pass (s) | Median per call (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 32.25 | 31.67 | 31.06 | 31.67 | 1.49 |
| GPU | 27.01 | 26.70 | 26.75 | 26.75 | 1.27 |

The camera was **2.80 times as fast** over the larger sample. Median end-to-end time on the smaller one fell **15.5%**. The [separate recount](../../../research/reading_speed/audit.py) matched every one of 144 timed responses to the earlier independent Photo call, including stop, decision marks, feedback and displayed pixels. Both implementations made 9,642 writing decisions over their three passes. Peak allocated graphics memory with both cameras present was 4.14 GiB. The speed measurements concern this workstation and these image sizes. Identical answers can include the same errors.
