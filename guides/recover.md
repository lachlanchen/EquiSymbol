# Teach the writer you tried in the browser

The portable HTML document contains the compact writer's 4,107,678 learned values. The same file can therefore serve as the starting point for a new course. There is no need to download a separate copy of that checkpoint.

## Recover one writer

Use a compatible installation of EquiSymbol with its learning dependencies. Supply the SHA-256 of the original document and of the corresponding `writer.safetensors` from a trusted release. For a private edition use its return receipt. Choose a new output path in an existing directory.

```sh
python -m equisymbol.recover writer.html \
  --document-sha256 "$DOCUMENT_SHA256" \
  --writer-sha256 "$WRITER_SHA256" \
  --output writer.safetensors

python -m equisymbol.model --weights writer.safetensors --sha256 "$WRITER_SHA256" \
  --question 'Translate into English. 这是一张图片。' \
  --pictures-only --output first
```

Recover the downloaded file. A page saved by a browser may contain a changed document or new elements with a different digest. The command reads the original bytes, checks the visual assets and the camera, reconstructs the named tensors and packs them again. It writes a file only if the reconstructed checkpoint has exactly the expected digest. It never opens a tab or executes the page.

## Change the model

Save a [visual draft](visual-drafts.md) with a correction. Its pixels specify the lesson. The HTML carries the starting weights. Use the [model API](model.md#continue-learning) or a [course](teach.md) to train a private copy, then [return the new writer to the browser](private-edition.md). To continue that same optimizer across sessions, retain the course directory separately. Recovering a writer for a new lesson gives it a fresh optimizer.

This procedure is specific to the compact writer format. A page that looks similar can contain different geometry or incompatible drawing assets. If the byte checks fail, keep the original file intact and compare its release and the installed package versions. [Compatibility checks](../evidence/stream-v1/ilm/model/recover/protocol.md) are separate from answer quality.
