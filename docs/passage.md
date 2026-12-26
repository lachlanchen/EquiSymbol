# Ask a question on the same page

This reader puts the question and the passage on **one sheet**. It can also read a photo with the question already on it. A change to the white space can help the visual network separate rows and letters. The original pixels remain recoverable.

[Results on six Chinese novels](../evidence/stream-v1/novel-pages/) · [Production replay](../evidence/stream-v1/passage/) · [Other questions and translations](language.md) · [中文](#中文)

## Start

For a full checkout, use the [one-GPU installation](language.md#start-on-one-gpu). For a sparse checkout, use `ilm-passage-files.txt` in place of `ilm-language-files.txt`. The same pretrained Qwen3-VL-8B-Instruct network and the additional 81,920 trained Plane coefficients serve all the questions in one session.

```bash
python -m equisymbol.passage \
  --text '初一，河桥图书馆在东门还书，西门领证。初二，两个窗口交换了位置。' \
  --question '初二在哪里还书？' --out reading
```

To repeat the reading on a photo or a saved sheet, pass `--source reading/sheet.png` or `--source reading/source/sheet` and a fresh output directory. Leave off the question if it is already on that page. For a separate picture of a question, pass `--question-file question.png`. The question file can also be an EQG strip.

## Keep one model loaded

```python
from pathlib import Path
from equisymbol.language import open_model
from equisymbol.passage import read

with open_model() as model:
    page = "初一，河桥图书馆在东门还书，西门领证。初二，两个窗口交换了位置。"
    first = read(model, page, "初一在哪里还书？")
    second = read(model, page, "初二在哪里还书？")
    print(first.text, second.text, second.stop)
    second.save("next-day")
    saved = read(model, Path("next-day/source/sheet"))
    print(saved.eqg == second.eqg)
    translation = model.ask("Translate the words in the image into English.", page=saved)
    print(translation.text)
```

For this library passage the model wrote 西门 twice. The page says 东门 on the first day. The second answer is correct after the two windows exchange roles. See [both saved readings](../evidence/stream-v1/passage/).

The model sees the picture of the combined sheet and a fixed instruction to copy the complete answer. It may generate any ordinary output, including an error. `answer.eqg` is the visible reply. `decisions.eqg` preserves the actual marks used during writing, including incomplete byte sequences. `sheet.png` and `view.png` show the original and the visual input before camera sampling. `reply.json` records the instruction, stop, decision boundaries, spacing map, hashes and visible text where readable. Keep the whole directory private for sensitive pages.

The [text typesetter](../research/twin_print/draw.py) checks visible glyphs before reprinting them in Noto Sans CJK. It uses the same Chinese labels and line wrapping as the reading study. The two layouts are `proportional` and `fixed_cells`. A positioned page or an unrecognized drawing travels as a picture. A separate question in that case goes below the passage. Use `spacing=False` or `--original-spacing` to leave even the white space unchanged. The spacing rule affects pure white gaps. It may be ineffective on textured paper. Fine details can still be lost when the model samples its image.

A reply ends naturally with `close` or `stop`. A `cap` means the model used all 128 decisions. The `--shortest` control changes the request to the shortest matching span. It can truncate an answer. The `--arm original` control removes the Plane rotation. Actual questions can have several valid spans. Check important answers against the page.

## 中文

直接输入短文和问题，模型会先把它们印在同一页上，再从页面写出答案。已有带问题的照片时，用 `--source` 传入，不必再写一遍问题。书页上没有问题时，可以另外打字或用 `--question-file` 传入问题的照片或字形流。想保留原始间距可以加 `--original-spacing`。

输出目录里的 `sheet.png` 是原页，`view.png` 是调整过空白的位置图，`answer.png` 和 `answer.eqg` 是模型写出的字形。把 EQG 交给同一个模型可以继续问或翻译。模型有时会抄错或补出原文没有的词。重要内容请对照原图。
