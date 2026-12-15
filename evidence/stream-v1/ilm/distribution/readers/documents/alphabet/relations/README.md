# A visual stream before and after decoding

Version 0.5.0 keeps the measured images along with two optional records. The first locates an answer in a source, even when the source is longer than the visual writer’s context. The second distinguishes names printed with exactly the same pixels. Editing or replacing a picture is possible without choosing a name.

[Installation](../../../../#install-from-source) · [Reader weights and training](../../../../../../jepa/impressions/relations/) · [Writing experiment](../../../../../../page-encoder/writing/feedback/external/) · [Offline verification](isolation.json)

## Match a new image to supplied examples

Install the `learn` extra for Torch. The standard span reader and the earlier alphabet are unchanged. The smaller index below uses a separate 124,480-parameter network. It learns which printings belong together and how different pictures relate. It needs the actual marks of a reference alphabet.

```python
from pathlib import Path
from equisymbol import ILM
from equisymbol.relations import alphabet

model = ILM()
keys = model.stream("日月山水")
book = model.page(Path("page.png").read_bytes())
index = alphabet(keys)
for k, hit in enumerate(index.align(book.tape).hits):
    if hit is not None:
        print(k, hit.position, hit.score, hit.gap)
```

Every nonblank query gets a nearest picture even if it has no matching class. The gap is a margin between neighbors. Calibrate acceptance on absent as well as present examples. Keep the original tape when the margin is small. The [fast CUDA path](../../../../../../jepa/impressions/relations/serving/) handles prepared masks. Its speed ratios exclude page cutting, language inference and the construction of the index.

## Print, pause and resume

The wheel includes the small autonomous writer. The optional Address writer needs a separate [two-file export](../../../../../../page-encoder/writing/feedback/export.json) of the trained 54.75 M model and its 34,840-entry print table. The files occupy 229,926,948 bytes. A new installation cannot obtain those weights from this wheel alone. Restore the model with `equisymbol.feedback.feedback(folder)` or the following interface. In this example `WRITER` points to that directory.

```sh
python -m equisymbol write --feedback "$WRITER" --keep-choices \
  --question 'Translate into English.
这是一张图片。' --maximum 3 --output prefix

python -m equisymbol write --feedback "$WRITER" --keep-choices \
  --question 'Translate into English.
这是一张图片。' --prefix-stream prefix/answer.html \
  --prefix-events prefix/events.json --maximum 61 --output suffix
```

Use new output directories. The second invocation writes only the continuation. The visible prefix plus its event boundaries carries the feedback. No spelling file is supplied. A deliberate edit can change the continuation. In the isolated check the unedited continuation reassembled to the same image as an uninterrupted 64-decision call. This example yielded “This is a picture.” On the arithmetic question “What is twelve plus five?” the same writer gave “Twelve plus five is 10.” Both are authentic [outputs](../../../../../../page-encoder/writing/feedback/external/interface.json). Neither is a measure of general accuracy.

The [choice record](../../../../../../page-encoder/writing/feedback/choice/) is optional. The learned spelling estimate, the unambiguous inverse and the row actually selected can all differ. A copied image may have no known spelling. Use `--pictures-only` without `--keep-choices` to omit the text and choice records.

## Read a whole page before writing

```sh
python -m equisymbol write --feedback "$WRITER" --question 'What word is printed here?' \
  --source-image page.png --pictures-only --maximum 16 --output reply
```

A page can hold up to 262,144 cells, subject to image, scanner and memory limits. For a query and source fitting 4,096 positions with structural markers, the [writer](../../../../../../../../radial/ilm/focus.py) passes every glyph unchanged. For a longer source a trained selector searches overlapping views. The writer receives a contiguous window centered on the chosen span and shifted inside the source boundaries. For a long question the selector uses the first and last 288 marks as its cue. If the question itself overflows, these two edges surround a selected part of its interior. The remaining space goes to the source. No answer tokens or user-supplied cut points are required. This method can miss evidence outside the final window.

In `answer.json`, `trace.focus` reports the selection and the intervals visible to the writer. Intervals are zero-based with an exclusive end. Raw decoder events use positions inside the assembled query. Each lifted cell in `origin` carries its original field and position. The output remains the exact copied picture.

The first installation refused the 5,360-cell Ayto image on the 4,096-position check. On the same image the revised system scored all 5,360 positions, selected 0–16, and retained the first 4,064 cells plus the full question and separators. All 19 copied cells matched the original tape. Swapping two input glyphs altered event scores without altering the final image. The automatic run took 9.39 s on one CPU core after scanning. No transcription or meaning grade was assigned to that example. [Boundary tests](../../../../../../../../tests/test_ilm_focus.py) cover nonzero offsets, overlong questions and a 30,000-cell document.

## Reproduction

The [release check](../../../../../../../../research/check_ilm_fifth.py) produced two byte-identical 25,851,219-byte wheels with SHA-256 `9b2a47022a7aea61336af09832ddf21fc40e56a2897a27486fac049814e55332`. It installed offline and compared every earlier exercise, the new indexes and a mark with two names. The [additional check](../../../../../../../../research/check_ilm_feedback.py) used an isolated installation with only the optional export and test inputs. Ten prompts in four input forms produced the same pictures, addresses and stops. On the first example in each of four translation groups, the CPU also reproduced the saved GPU picture, spelling estimate, stop and choices. Neither check required access to the research tree from the installed model.
