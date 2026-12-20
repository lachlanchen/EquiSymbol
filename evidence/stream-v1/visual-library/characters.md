# Reading historical forms in the local edition

The [source check](characters.json) found **28,204 distinct Chinese headings**, 14,468 with a historical picture and 6,355 with pictures from two or more script categories. For 水 and 木 the local reader now has six illustrated stages each. It can return original strokes even when the corresponding shape has no printed code point. The [regular edition](interface.md) remains available for all the formal comparisons.

### Try it on this workstation

From the repository root, start the [visual desk](../visual-dialogue/interface.md) with the character option. The private edition is identified by the digest of its manifest. The desk verifies both the index and the picture file. A different local build can have a different digest.

```sh
python -m equisymbol.visual_dialogue.web --device 0 --model untouched \
  --library untouched --characters fcabf5737b4f622c381b1818144fb3fafbeb695847ae3d520a7e386b11ba739e
```

Open [the 水 question](http://127.0.0.1:8193/?sample=water&lang=zh), edit it freely and choose **Look up in books** (查图典). The example supplies only a question. Check the heading, the order of the returned images and their source addresses. Choose **Use as source page** to ask the ordinary writer about that page. The visual writer can make factual errors. A source label records a collection's cataloguing, which can differ from another edition's.

The same option works in `python -m equisymbol.visual_dialogue.reference` and with the trained book reader. Omitting `--characters` leaves the local extension closed. A generated single-character title with a matching entry opens this edition. Other titles continue to use the regular shelf. The two editions do not merge conflicting evidence. Each pictured page holds at most nine distinct pieces. Some records are too long or fall outside the installed fonts.

### Rebuild and check

The original data and the local training inventory are required. See [sources and selection](local.md) for access and attribution. Keep the local catalogue, picture archive and manifest and book screenshots private. On a machine without an existing edition, run these steps once, substituting the printed digest for `EDITION`.

```sh
python -m research.visual_library.characters
python -m research.visual_library.check_characters EDITION
```

The replay checks the complete release on disk. It reports a mismatch if the local build, source hashes or audit code differ. The index occupies 57,968,000 bytes including the illustrations on this machine. The independent check recovered all **27,767** selected 32- or 64-pixel drawings from their original addresses. It verified the inverted polarity of the smaller rasters. For the ten declared headings it recomputed the most representative drawing from all pairwise ink intersections for 58 available stages. All 90 page rectangles, including typeset readings, passed through the glyph stream and matched their page pixels exactly.

One early build rejected its own readback because some headings are unassigned in the runtime’s Unicode version. The index now applies the shelf’s printable-title rule and records rejected occurrences. It omits 98 source heading records and 58 picture records after all filters. These are occurrence counts, not unique character totals. The checks above test transport. They do not score question answering or infer how a character evolved.
