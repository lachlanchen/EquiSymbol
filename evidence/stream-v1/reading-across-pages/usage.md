# Open a document collection once and ask new questions

The model looks for a passage in two to sixteen articles. It can read a photograph of one page, an existing stream of unlabelled pictures for the next, and a typed passage for the third. Each question can mix the same input forms. The model returns the actual marks from one selected article. It cannot assemble an answer that requires writing new words or combining fragments from several sources.

The [collection reader](../../../equisymbol/collection.py) shares prepared articles between questions. The camera identifies the first line of a photograph as its heading. The remaining lines form the body. A page the camera cannot read stays in the list, with a reported error. Prepare headings and bodies separately if they are already available as glyphs. Use an image of the page for automatic cutting.

```python
from equisymbol.collection import CollectionReader

reader = CollectionReader.load(manifest, checksum, device="cuda")
pages = reader.open([photo_bytes, (heading, page_of_glyphs), ("History", text)])
answer = pages.ask(question)
if answer.issue is None:
    print(answer.location.article, answer.location.start, answer.location.stop)
    print(answer.spelling)
    original = answer.evidence
    proposed = answer.visual
```

Article indices and glyph positions start at zero. Count through the heading, one separating space if both fields are nonempty, and the body. The stop is exclusive. Original image rectangles are in pixels and may include a missing position for the separator. The answer mass compares valid intervals on the chosen pages. It is conditional on the images and selection, and does not estimate factual correctness.

For a command-line request, save a file with two arrays. The following is an illustration of input syntax. It makes no claim about the answer.

```json
{
  "articles": [
    {"image": "print.png"},
    {"title": "Notes", "body": ["An unidentified form ", {"mark":"shape.png"}, " in the margin."]},
    {"title": "Paragraph", "body": {"ink":"article.html"}}
  ],
  "questions": [
    "Which form appears in the margin?",
    ["Where does ", {"mark":"shape.png"}, " appear?"]
  ]
}
```

Use a relative path beside or below the request file. A single mark inserts one arbitrary image. An ink sheet contains a whole sequence. A JSON object with a `tokens` array decodes native token IDs to the same printed stream.

```sh
python -m equisymbol.read_collection request.json --manifest "$MANIFEST" \
  --checksum "$PIN" --output responses --device cuda
```

Use `--selection all` to consider every article. The default here is the experimental linked index. The main reader's default is unchanged. Search, selection and spelling are computed again for each question. Each successful answer in `result.json` names two original-size lossless HTML sheets, two PNG previews and a little-endian float32 file. The last file records the short logits of the [implicit simplex](../../../equisymbol/glyph_projection.py) for each returned visual glyph. Use `--pictures-only` to omit spelling and these logits. This preserves a mark even when no character code is suitable. The numbered original sheet can be supplied to another request as ink.

The command requires a local trained collection manifest, its digest and the linked files. It reads no training texts and needs no teacher or network service. The index kernel uses a C++17 compiler. This is a source checkout interface. [Training design](training.md), [inference conditions](inference.md) and [evaluation design](protocol.md) describe separate steps. The HotpotQA study charges image reading anew on each question, even though an interactive collection can reuse it.
