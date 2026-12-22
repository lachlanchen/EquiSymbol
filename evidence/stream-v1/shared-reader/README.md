# A question can be a picture

[Live application code](../../../equisymbol/sightline_model.py) · [What the reader actually said](../sightline/) · [Individual and batched readings](protocol.md) · [Train from your own pages](../visual-lessons/) · [中文](#读图和取回字形)

Ask the reader a question. Give it a photograph if you have one. **Read visually** makes a typed question go through the visual encoder. If you already have marks from a previous reply, they can go straight back in. The 8B model, optical reader and writing alphabet stay loaded as the task changes.

[![The model reads an illustrated workshop notice and a pictured question](../sightline/examples/calendar.png)](../sightline/examples/calendar/)

## Start with a short checkout

The following pinned checkout contains 288 files, about 172.0 MB before Git metadata, Python libraries and the language model. It includes a complete research page for practice. It runs without any of the private dictionaries or experiment inputs. Use Linux, one 24 GB CUDA GPU, Python 3.10, Pillow with RAQM and fonts from `fonts-noto-cjk`, `fonts-noto-core`, `fonts-hanazono` and `fonts-dejavu-core`. The [installation notes](../sightline/#run-locally) describe the verified 8B snapshot and storage.

```sh
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git sightline
cd sightline
rev=a0528eb0974776ca9f5dac4e519262be13e0fb0a
git show "$rev:sightline-model-files.txt" | git sparse-checkout set --no-cone --stdin
git checkout --detach "$rev"
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.sightline_model --serve
```

Open [the local reader](http://127.0.0.1:8198/) on the same machine when it prints the address. For a remote workstation forward TCP port 8198 over SSH. Enter a question directly or open a page. After a reply, save its marks or edit a mark in the original and ask again. Close the model with Ctrl+C before starting the Python or shell examples. The GPU lock permits one reader at a time.

## Ask three ways

Use new output folders. These examples use the same general weights. For several questions in succession, keep the reader open in Python to pay the start-up cost once.

**Type a question and let the model read the print.** To compare with the ordinary vocabulary path, omit `--sight` and change the output directory.

```sh
python -m equisymbol.sightline_model --sight \
  --text '请用一句话解释林和木的字形关系。' --out woods
```

**Use a complete page.** The full page and a printed question reach the model as separate images. Compare the answer with [the existing conversation](../sightline/examples/table.png) and [the page](../sightline/article.png).

```sh
python -m equisymbol.sightline_model --sight --view full2560 \
  --page evidence/stream-v1/sightline/article.png \
  --text 'How many more Chinese drawing requests did Action get right than Convolution? Show the subtraction.' \
  --out subtraction
```

**Ask about the first reply.** This command sends a saved strip as the source and asks for a new answer. It has no access to the earlier conversation.

```sh
python -m equisymbol.sightline_model --page woods/answer.eqg \
  --text 'Translate the passage into English.' --out translation
```

The result folder includes `answer.png`, `answer.eqg`, a trace of the earlier marks in `decisions.eqg` and the model and stop record in `reply.json`. An answer can be legible and false. A natural stop records completion of writing. It says nothing about factual accuracy.

## Read words in a photograph

Use `--photo` for a short question about a menu, label or street sign. Keep the original pixels. Enter the question as text or give its printed image. The reader stops after at most 32 decisions in these examples. Change `menu.jpg` to your own file.

```sh
python -m equisymbol.sightline_model --arm ink --photo --sight --phrase \
  --page menu.jpg --text 'What time does breakfast end?' --limit 32 --out breakfast

python -m equisymbol.sightline_model --arm original --photo --phrase \
  --page menu.jpg --text 'What time does breakfast end?' --limit 32 --out typed
```

In the first request the reader sees two pictures. In the second it sees the same scene with a typed question. Both produce `answer.png`, `answer.eqg` and the intermediate writing trace. Never take an answer as evidence without checking it against the page.

The checkout includes three trained updates. `answer` learns the reference replies, `ink` adds prediction of their visible beginnings and `shuffle` uses a permuted assignment. Across [5,000 questions](../ink-prediction/), Ink earned 77.52% credit on printed questions against 75.12% for Original, 77.38% for Answer and 77.42% for Shuffle. With the questions typed, Original led at 83.40%. Original remains the default. [Compare six readings](../checked-answers/) when disagreement matters. Versions of the same model can agree on a wrong answer.

## Read a table or a document

Use `--document` for a short answer to a typed question about a page. For dense pages `--view full2560` had the best measured accuracy. `--view full1280` spent about half as long. Both keep the whole image. In the [paired comparison](../optimal-view/) the two settings gave 2,227 and 2,098 exact replies on 2,801 infographic questions, with mean times of 845 and 423 milliseconds on one RTX 4090 D. The application also turns raw images into editable pages. The benchmark times exclude that editor and application startup.

```sh
python -m equisymbol.sightline_model --document --view full2560 \
  --page evidence/stream-v1/sightline/article.png \
  --text 'In the row Pictures in place, what was the Frozen Right count?' \
  --out frozen-column
```

The [returned marks](../sightline/tables/4/full2560/answer.png) read 159. Both experimental zoom methods gave [247](../sightline/tables/4/variable/answer.png). See [all four questions and their replies](../sightline/table-answers.md) before choosing an input resolution.

## Keep the model open

```python
from pathlib import Path
from equisymbol.sightline_model import opened
from equisymbol.visual_dialogue import reading

with opened() as reader:
    raw = Path("evidence/stream-v1/sightline/article.png").read_bytes()
    sheet = reader.inspect(raw)
    print(sheet.inspect())
    restored = reading.restore(sheet.assets())
    assert restored.picture().tobytes() == sheet.picture().tobytes()
    result = reader.read("How many signs did Action wrongly divert? Give only the number.",
                         page=restored, mode="full2560", document=True)
    print(result.answer.text, result.answer.stop)
    again = reader.read("Spell out the number in English.", page=result.answer.displayed)
    again.save("spelling")
```

| Operation | What the reader sees | What comes back |
|---|---|---|
| `read` | A question alone or with a page. Use `sight=True` to force the question through the eyes. | Free glyph writing, normally up to 192 decisions |
| `read(..., document=True)` | A page and a question the alphabet can recover exactly | Short writing with a 64-decision limit |
| `photograph` | A scene and a typed or pictured question. Use `phrase=True` to append the short-answer instruction to a readable question. | Free writing with a default limit of 32 decisions |
| `choose` | One page, a question and four alternatives. The printed methods move letters and positions. | A one-letter command, the selected input and a strip holding the visible answer |
| `inspect` | An image, string, glyphs or encoded pieces | Editable input with positions for detected regions of a page |

For a four-way request, supply a page and `--choose printed` with four occurrences of `--option` or `--option-file` in source order. Selection uses supplied alternatives. The exact input goes to `answer.eqg`, the rendered option to `plate.eqg` and the decision to `command.eqg`. With `--choose typed` the plate is a preview. Other experimental arrangements are described in the [diagram study](../diagram-coupling/protocol.md).

## Does the installed reader agree with the experiment?

In the [fresh installation test](result.json) the foreground reader processed **608 requests** individually using the [published weights](../ink-prediction/). Each experiment contributed one question on each of its first 32 distinct images. We compared the same inputs under the same conditions with the stored batched or prefix-sharing measurements. Labels played no part in the comparison.

| Photograph, complete packet matches out of 32 | Original | Answer | Shuffled | Ink |
| --- | ---: | ---: | ---: | ---: |
| Pictured question | 31 | 32 | 32 | 32 |
| Typed question | 32 | 31 | 32 | 32 |

Stops agreed on all 256 free responses. The visible packets agreed on 254. Of 352 selections on [science diagrams](../diagram-coupling/), 345 agreed in option and pixels. All 128 single printed selections matched. On the typed sheets two Original, one Shuffled and one Ink choice differed. With Ink there was one difference in each of the three multiple-reading conditions. All four requests repeated after restoring the original weights matched the first run. The same visual input and model can yield a different reply when the numerical execution changes. The batch figures describe that execution.

On one RTX 4090 D the Ink reader took a median 1.304 s for a free answer to a pictured question on a photograph, 0.620 s for a printed choice and 0.999 s for four crossed readings. Standalone restoration took 31.7 s. The process with all four settings took 710.5 s including restoration and verification, reached 18.88 GB allocated on the GPU and used 102 kJ measured at the whole board. The installed reader used a linked 17.55 GB pretrained snapshot, 162 MB of additional weight files across the checkout and 10.2 MB of repository software. These figures exclude the framework and system libraries.

## What passes between the eyes and the writer?

The line reader proposes rectangles. A stream holds their pixels and a background with positions. Keeping the background means an unrecognised mark can survive a missed cut. A rectangle may cover several letters or part of one. The visual encoder reads the reconstructed image. For the question, a successful round trip through the known glyph alphabet allows a shortcut through the ordinary input vocabulary. Use `--image` for a photographed question, `--glyphs` for a saved strip or `--tokens` for the [encoded input format](../../../READING.md#save-an-answer-and-read-it-again). Put any of these next to `--text` to interleave them.

During free writing the model scores its vocabulary. Each accepted action commits a sequence of marks and a boundary. [The feedback code](../../../equisymbol/visual_dialogue/surface.py) recovers the next input identity from those marks. This path can carry byte fragments, so the final display can differ from the intermediate strip. A caller may supply a new mark without a character code. Choosing or copying that mark and inventing a new mark from scratch are different capabilities. The free writer still has a finite vocabulary.

## 读图和取回字形

网页上可以直接提问。勾选“按图像阅读问题”，模型会先看到排印后的问题。也可以打开一张图作为原稿，把另一个问题打出来或拍下来。答案可以存为图片或字形流。要改一个字再问，保留原稿的背景和位置，改动后重新提问。上面的三个命令依次演示了看字、读整页和把字形答案当作新原稿。
