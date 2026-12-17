# A picture can be the answer to one question and the source of the next

[Browser checks](studio/browser.json) · [Offline installation](deployment.json) · [Local launch](launch.json) · [Model](../../../equisymbol/visual_language.py) · [Evaluation](../visual-reading/)

A photograph goes through a learned detector. Typed letters and token pieces are printed. An isolated mark can enter unchanged. All four paths lead to a sequence of pictures. The reader can quote an interval with the original marks, the writer can draw or copy marks, and the completion head can fill selected holes. Optional spelling comes last. The model can therefore return a mark without assigning a character to it.

[![Question about a pictured letter beside a selection of the original marks](studio/letter.png)](studio/letter.png)

| Input | Returned in the browser | What the response shows |
| --- | --- | --- |
| [Printed note](studio/letter.png) about finding a notebook | station cafe | The question asks where Mia found it. The highlighted interval identifies the place. Only a PNG carries the note. |
| [Chinese note](studio/river.png) asking who sent a postcard | 星期三，小陈 | The person is 小陈. The interval also includes the day. |
| [Translation](studio/ink.png) of 这是一张图片。 | This is a big problem. | The pen produced readable English and changed the meaning. The input describes a picture. |
| [First three letters covered](studio/fill.png) | Three drawn marks | Changing the concealed input to XYZ left both the predictions and filled page identical. The marks resemble lower-case letters and have no exact assigned spelling. |

The examples were fixed before running the [browser check](studio.md). All 12 checks passed, including edit, undo, reuse of an answer and re-entry of an unassigned mark. The [phone layout](studio/phone.png) was checked in a narrow browser window. The interface uses the local CPU. It runs the selected operation on every request. It has no access to the dictionary in the separate origins view.

The installed default has 20,732,233 learned parameters across the eye, reader, writer and line camera. Using Joint instead brings this to 21,156,826. These totals include a single copy of the shared spelling weights. The wheel contains both camera choices and occupies 113,792,436 bytes, excluding the Python and system dependencies. An isolated installation reproduced both cameras’ reading, writing, hidden-mark, completed-page and single-mark checks. Fresh command-line runs on one CPU took 3.86–4.34 seconds including startup. The writing check measures reproduction of the output, even when a response used its whole budget of 192 steps.

## Try a page

On the machine hosting the running service, open the [pictured letter](http://127.0.0.1:8180/visual?sample=letter&run=1) or the [Chinese example](http://127.0.0.1:8180/visual?lang=zh&sample=river&run=1). The address is local. These examples supply the inputs. The model computes the answers when the page opens.

Use **Read** to select a quotation, **Write** for a new glyph sequence or **Redraw** to replace marks hidden at nominated positions. Choose **Glyphs only** to see only the pictures. The order of input parts is preserved. A glyph sheet from the output can enter a later question, even when no Unicode character is available. Inspect the original crop before trusting a proposed reading. An automatically selected passage can be wrong or incomplete.

### With the installed wheel

Supply your own image in place of `page.png` and use a fresh output directory. This release runs offline after dependencies are installed.

```bash
python -m equisymbol.ilm read --question "Who is speaking?" \
  --source-image page.png --output quotation
python -m equisymbol.ilm complete --source "The ship sailed." \
  --hide 4 --output completion --pictures-only
python -m equisymbol.ilm write --question "Tell me about the sea." \
  --maximum 128 --output reply
```

`result.json` records the selected model, actual completion condition and file identities. Inspect the answer image or reuse `answer.html` as a glyph sheet. `--camera joint` selects the experimental camera. The original and accelerated paths can be compared with `--no-reuse` and `--reuse`. The [model code](../../../equisymbol/visual_language.py) and [offline installation check](../../../research/visual_language/package.py) are public. The trained wheel stays with the local installation. A source checkout alone does not contain this state.

## Cost of measuring the same glyph twice

[Rule](reuse.md) · [Table](optical.json) · [Original times](../visual-reading/result.json) · [New runs](freeze.json) · [Comparison](reuse.json)

A single-glyph encoder gives a deterministic measurement of a picture. For an exact match in dimensions and all four channels, the table returns 128 half-precision measurements and 256 bytes of reduced ink. Equal measurements alone do not identify a picture. A new picture, even one with a changed alpha byte, still passes through the original encoder. Page layout and comparisons between positions use the original pictures. The table contains no questions, passages or answers.

The optical table occupies 14,609,440 bytes for 28,534 reference pictures. Its numerical rows use 512 bytes each. Measuring the references took 156.52 seconds on one CPU. Restoring the table took 135.7 ms. Both costs are separate from warm reading.

| Camera | View | Original s | Table s | Median ms | 95th ms | Original / table | Qwen / table | Enabled |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Local | PNG | 5.563 | 4.982 | 37.30 | 64.38 | 1.12 | 7.84 | yes |
| Local | JPEG | 5.866 | 5.145 | 38.26 | 69.03 | 1.14 | 7.23 | yes |
| Joint | PNG | 4.723 | 3.728 | 25.94 | 50.75 | 1.27 | 10.47 | yes |
| Joint | JPEG | 5.142 | 4.105 | 31.79 | 55.16 | 1.25 | 9.05 | yes |

Times in seconds are medians of three warm passes over 128 individual questions. Milliseconds describe individual calls with the table. Both paths start from the same encoded images and question strings and end with the spelling. Rows use the [original generator](../visual-reading/generator.json) on the same RTX 4090 D. No page survives between questions. The final column records which paths passed their own correctness and speed tests.

### Agreement and the limits of reuse

Both cameras gave the same selected intervals, source marks, proposed pictures and spellings as before on all 10,240 requests. This total includes question erasure and separated-glyph controls on 512 pages. All 1,536 timed replies repeated their decisions. The [complete collection results](../visual-reading/) carry over. A binary agreement test hides a numerical distinction. Scalar scores changed in 5,682 of 6,144 Local requests and 3,755 of 4,096 Joint requests. The largest absolute change was 0.000153. Replacing calls to the encoder changes the sizes of batches processed by numerical kernels. The experiment establishes agreement of these decisions on these inputs.

The [comparison](../visual-reading/) required improvement on clean and compressed images to switch the default camera. The clean interval reached zero. Local therefore remains the default. Joint with the table completed the clean pass in 3.73 seconds versus 39.04 for Qwen, and the compressed pass in 4.11 seconds versus 37.17. These times include the many long replies of the generator. They concern passage selection, where English reviews still miss the required quality margin. A factor of a hundred applies only to the number of learned weights here.
