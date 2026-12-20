# Look up an illustrated entry

For queries about additional characters such as 水 and 木, see the [local edition and its source checks](characters.md).

Open the [visual desk](../visual-dialogue/interface.md) with the book option enabled. The same reader handles the picture of your question, spelling the headword and choosing the patches. A lookup consults a local reference book. This mode needs the private book files and the original vision model.

```sh
python -m equisymbol.visual_dialogue.web --device 0 --model untouched --library untouched
```

Visit [the local desk](http://127.0.0.1:8193/?sample=ox&lang=zh) on the machine running the command. The `ox` and `nautical` shortcuts fill the question box with questions about **training headwords**. They carry no stored answer. You can edit the question, paste its photograph, import a glyph stream or provide a list of token IDs. Choose **Look up in books**. This operation always reads a picture and ignores any other open page and conversation. The direct text switch applies to ordinary dialogue.

The reader can stop early, give the wrong title, miss the entry or choose the wrong rows. Its choice of rows appears as the original patches with their printed labels. Open **Headword, actions and sources** for the actual prediction, stop, source references and local downloads. An EQG packet keeps even an unnamed drawing. A numbered row can represent a phrase. A name displayed below a picture comes from the reference, and the book may disagree with other editions.

Choose **Use as source page** to open a picture of the returned page in the ordinary reader. This replaces the current source and clears its conversation. You can then ask any question about those images. Only page pixels cross over. A generated explanation may go beyond what the book supports.

With a complete fitted release, `--library adapted --book-expected SHA256` verifies the extra weights. The ordinary writer and the dictionary update are never active on the same forward pass. The independent command line entry writes to a new directory.

```sh
python -m equisymbol.visual_dialogue.reference 'What are the parts of nautical?' --arm untouched --device cpu --out ./reading
```

Use `--as image`, `--as tokens`, `--as glyphs` or `--as layout` with a filename or layout directory in place of the words. The record includes the pictured question, both forms of the headword stream, source and weight identities, and any page that opened. For a quotation, compare `answer.eqg` and the original-size PNGs in `returned/` against the rectangles in `entry.png`. The combined PNG is a scaled preview. Keep the source material and packet downloads private. Consult the [paired evaluation plan](protocol.md) for the scope of any quality measurement.
