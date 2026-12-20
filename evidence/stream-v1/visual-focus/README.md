# Where the question points

The [illustrated reader](../visual-library/) needs the subject of a question before it can open the right page. A learned pointer predicted a location in the question. Its crop can be returned directly, even for an unfamiliar mark. A second operation compared the crop with the strokes of printed headings. In this experiment an accepted match always replaced the ordinary prediction.

On 128 new character families the pointer recovered many headings. It also selected characters in the surrounding question. On 96 English families **all 63 accepted optical replacements were wrong**. This cost 54 complete answers. The original reader remains the default.

| Subject and score | Ordinary | Pointer allowed to replace |
|---|---:|---:|
| Character titles | 292/512 | 413/512 |
| Complete character answers | 281/512 | 393/512 |
| Both question orders, same language | 126/256 | 181/256 |
| Word titles | 360/384 | 299/384 |
| Complete word answers | 344/384 | 290/384 |
| Both question orders, same language | 162/192 | 136/192 |

A complete answer requires the correct page, all requested original pictures in order and a natural stop. The paired change over families was +21.9 percentage points for characters (95% interval +13.3 to +30.5) and −14.1 for words (−18.5 to −9.9). The character answer rate missed 80%, and word retention missed its margin. Four questions per subject followed known request patterns with mild camera distortion. [Selection and criteria](protocol.md) · [Source count](sources.json) · [All outcomes including the earlier families](result.json).

## Recognizing a role in the question

When a historical drawing replaced the printed character at the same address, the pointer remained within five pixels per axis in 424/512 cases, compared with 408/512 with the printed character. This experiment tested location alone. The [mass bound](certificate.md) certified 390 locations on ordinary print, including three cases with an incorrect title. The first numerical audit computed all positions but failed to serialize a NumPy Boolean. After a [serialization fix](https://github.com/lachlanchen/EquiSymbol/commit/0e12864c), the audit alone was repeated. [Completed counts](coverage.json) · [Proof check](proof.json).

## Cost and use

The [fit](fit.json) used 749,355 trainable parameters and took 121 seconds on one GPU. The [alphabet](alphabet.json) takes 15,476,168 stored bytes and 70,834,708 array bytes. A complete consultation also uses the visual language backbone, illustrated writer and book files. [Component timings](emissions.json) · [Interface](interface.md) · [20 input checks and browser runs](application.json). The [follow-up experiment](../verified-heading/protocol.md) requires an additional check against the whole printed heading.
