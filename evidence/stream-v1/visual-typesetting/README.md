# A reader can return the picture and the letters separately

[Plan](protocol.md) · [Training](method.md) · [Choice rule and print collisions](units.md) · [Evaluation](result.json) · [Browser](browser.json)

![The answer to the reverse-order request for 水, with the drawings and the reading returned by the experimental writer](examples/water-back/answer.png)

The reader can quote a drawing in its original pixels and switch to separate, editable glyphs for the pronunciation. On [this question about 水](examples/water-back.png) it returned the seal form, the reading and the oracle form. The [same entry requested in the other order](examples/water.png) got no answer. All [six attempts](examples/) opened the intended entry. The reader stopped correctly when a requested drawing of 地 was [missing](examples/earth-missing.png). It also stopped when asked about [available material](examples/earth.png). The [tree](examples/tree.png) came from an image, the second 水 from a [glyph stream](examples/water-back-input.eqg). These examples use the open edition.

## What happened on other pages?

We reserved [64 additional families in each collection](sources.json). Each had two mixed requests in each of two languages plus a picture and a spelling control. A pair requires the correct page, every drawing intact, every typed glyph read back exactly and an explicit stop in **both** arrangements in one language. Each cell below gives successes out of 128 pairs. The last column counts individual requests on supplied pages where one required item was removed.

| Material | Writer | Find and answer | Right page supplied | Rows rearranged | Stopped on missing /256 |
|---|---|---:|---:|---:|---:|
| Chinese forms | Split | 48 | 89 | 87 | 0 |
| | Repeat | 62 | 118 | 116 | 0 |
| | Omit | 51 | 91 | 84 | 256 |
| English entries | Split | 39 | 39 | 39 | 0 |
| | Repeat | 13 | 15 | 16 | 0 |
| | Omit | 15 | 15 | 11 | 226 |

Split is the prior writer. Repeat and Omit learned the two decisions of which row to return and how to return it. Each received a second view in training, either intact or with a required item missing. Omit learned to refuse missing items in both collections. It also refused **36/256** intact mixed Chinese requests and **56/256** intact mixed English requests even given the right page. Both exceed the registered limit of 5%. Its end-to-end success on picture and spelling controls was 32 and 37 of 64 for Chinese, 54 and 19 of 64 for English. Split scored 36 and 36, 54 and 43 respectively.

Against Split, Omit gained 15 pairs and lost 12 for Chinese and gained 6 and lost 30 for English. The paired 95% intervals over families were −7.0 to +11.7 and −28.1 to −9.4 percentage points. Against Repeat the corresponding counts were 1 and 12, 7 and 5, with intervals −14.8 to −3.1 and −3.9 to +7.0 points. We kept this writer experimental.

## Where the reader loses information

Repeat solved 118 pairs when shown the right Chinese page, falling to 62 when it had to find the subject. For English it solved only 15 even with the page. The print inventory supplies an independent explanation for some of the losses. Exact recognition of every individual printed cell was possible on 305 of 320 requested Chinese runs and 136 of 320 English runs. For English, 381 of 7,202 cells had several indistinguishable readings and 31 more lacked identification. An original picture survives even when several spellings share its pixels. The [inventory and proof](units.md) describe this distinction. A reader that also has surrounding words might infer a spelling. That would require a separate test.

[Repeat](repetition.json) and [Omit](omission.json) trained for 1,536 updates each, taking 2,189 and 2,092 seconds on one RTX 4090 D, with peak allocations of 8.52 and 8.53 GB. Whole-board energy over the recorded intervals was 620 and 598 kJ. Each writer has 6,227,969 trained parameters, including 2,049 for separating bitmap and cell outputs. The 24,920,852-byte update requires the 2,127,532,032-parameter backbone, visual input layer and index. Two collection starts stopped before saving a response set because of missing provenance and row numbering. Both were corrected before the [joint release](freeze.json). The weights and evaluation criteria stayed fixed.

On a workstation with the local assets, inspect the open edition with

```sh
python -m equisymbol.type_reader --device 0 --experimental --expected 3b6964b95e0c35e2df3682ba8c1ce71c1e631233a2ee2b0f28e5c5d54f872d4e --serve 8194
```
