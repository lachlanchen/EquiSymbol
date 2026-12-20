# Ask the visual reader to find a character

The reader sees your question as a picture. A learned point marks the character of interest. If the printed shape has a clear match in the shelf alphabet the book opens at that name. On other requests the book reader writes the heading from the question as usual. The entry supplies a temporary alphabet of drawings and quotation strips. In mixed mode, ordinary writing can occur between the pictures.

This local command uses the [shared reader](../visual-dialogue/combined.md), the installed weights and the licensed reference files. Run from a prepared workstation.

```sh
python -m equisymbol.visual_dialogue.focus '牛字先给我甲骨文，再给我篆书，最后附上拼音。' \
    --out ./first-reading --device 0
python -m equisymbol.visual_dialogue.focus 'For 木, show its bronze form, type the reading, then show its seal form.' \
    --out ./second-reading --device 0 --mixed
python -m equisymbol.visual_dialogue.focus --serve 8193 --device 0
```

Use a new output directory each time. Open the printed loopback URL in a browser on the same computer. The equipment is shared with the trainer. Use CPU inference or wait for the card to be free. The automatic address path is available after the [full comparison](protocol.md). A failed comparison requires an explicit `--experimental` for inspection.

* Give the question directly or use `--as image` for a PNG or photograph, `--as glyphs` for a complete EQG stream, `--as tokens` for JSON containing vocabulary and ids, or `--as layout` for a previously exported page directory. Text and tokens pass through the same printer. Images pass through the page decomposition and retain their source pixels.
* Inspect `question/image.png` and the focus record in `reply.json`. When the pointer acts, `focus.png` and `focus.eqg` preserve the uncorrected crop, even if there is no usable reading. An optical heading in `title.eqg` contains the actual crop. Its proposed transcription is separate. When the reader writes a heading, the title stream contains its own output.
* On a lookup hit, `entry.png` records the visible page. `answer.eqg` is the actual sequence. The PNG is a display of the same marks. In mixed mode, individual runs retain drawing positions and typing. A mistake in the selected page can change every answer cell.

## Application check

Use the same trunk in one process. Test two Chinese character requests differing in a single printed cell, the English word request from the desk and a second language request for ordered marks. For each use text, actual tokenizer IDs, anonymous cells and an image of the same print. Compare the exact input pixels, selected heading, optical crop, page status, answer packet and stop. Also use a separate camera treatment and a browser with a newly typed question and an uploaded photographic question. Capture exchanged original cells and labelled photographs using the existing renderer. Record every failure. These are functional tests and familiar examples. They provide no additional independent estimate of reader quality.
