# Read a page without assigning every mark a name

Drop a page into the [glyph workspace](README.md). Download its input `.eqg`
to preserve the detector's proposed regions in order. A second strip,
when available, is a different object.

* For a rubbing, the second strip shows predicted strokes.
* For a tablet, the classifier selects signs from a photographic catalogue.
  Its numbers are catalogue indices.
* For vertical text, the string underneath is a tentative reading. The
  pictured glyphs survive an empty or incorrect reading.

An isolated photograph can also travel as one unlabelled cell (up to two
million pixels). With more than 1,024 proposals the display skips the second
image layer. Keep the uploaded page for margins, layout and missed signs.

[Camera check](camera.json) · [independent readback](../../../research/check_stream_facsimile_desk.py) · [illustrated questions](../illustrated/README.md)

## Browser check

The first example from each ledger was uploaded to Chromium without manual
cropping. The five files passed symbol decoding and a second round trip
through framed PNG pages. For clay, each rectangle was cropped again from
the JPEG and every catalogue glyph read directly from the selected record.

| Source | Ordered crops | Separate predicted images |
| --- | ---: | ---: |
| Heji 2 | 5 | 5 |
| P334926 | 173 | 173 |
| Vertical page | 465 in 24 columns | — |

Two initial automated downloads yielded empty files. Repeating the downloads
succeeded. Each of the five verified files was then uploaded into a fresh
page and downloaded three times. All 15 returned files matched byte for byte.
The cause of the two empty captures is unresolved. These are tests of file
integrity. A missed sign or an incorrect reading can still pass this test.

## Local installation with the research assets

The camera, catalogue, shelf and reader weights require the private assets on
the training host. A fresh checkout alone is insufficient.

```sh
python -m radial.stream_desk --local-plates --script 23e4a6c87ee303f703c59d8c0f2fb27dbea4a787c76ef5bb2bbcb5bd6847c0c0 --outlines --keep-ink --context dda986012476578e420f40516f17a438133a8c9435f97b2eeffb52f0e0aa5fb8 --inscriptions --card evidence/stream-v1/assistant/model.json --sha e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608 --illustrated a4822c8f270e44cafa6f514e857f2e55f4c19e31e44ae0319aaca3f7395167b9 --mixed 4b4529032531791172ba0748612b5500126a74c205b65e6167116518236a3294 --affinity --historical-pages
```

Open the loopback address with `/?mode=reference` to ask an illustrated
question or `/?mode=mixed` for a mixed stream. These links only select a
model. Example buttons fill the question field. Submit runs inference.
The reference model proposes an index term and consults the local
collection. Its next pass can emit text and addresses into that entry.
Check the title and citations. The question “请解释水字的来历和读音，配上甲骨文和金文。”
produced the search term “水字” and missed the page for “水” in this release.
