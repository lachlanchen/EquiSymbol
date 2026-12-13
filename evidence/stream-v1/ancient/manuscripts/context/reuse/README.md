# Read once, ask again

[Open the local page reader](http://127.0.0.1:8180/pages) on a workstation with the matching [visual desk](../../../../desk/). Load a vertical scan. The detector locates signs and orders the columns right to left. Choose a sign from the page, enter a printed character, or bring a drawing from a different page. The `@` in a question marks the position of that picture. For example, try “On this page, copy the sign just before @.”

The display shows the query, strongest optical match, and actual output as separate pictures. You can open the inspector, bias a particular page position, decode again, and undo the intervention. Numbering in the interface starts at one. In the saved trace it starts at zero. A probability describes the model's own action distribution. A confident wrong action remains possible.

## Keep the form when the name is unknown

* **PNG** saves the original selected crop. **.eqg** holds an ordered sequence of text and drawings, including their original pixels. The page and the complete question have their own downloads. You can feed them back without finding the positions again.
* **.eqv** carries one activation and recoverable ink. Use the same glyph reader to reopen this file. The first verification attempt used an earlier reader and correctly rejected the profile. The [replay with the active profile](browser.json) checked the full page, question, answer, trace, PNG and feature file.
* A separate, temporary page record lives in browser memory. It contains optical features, one ink flag per distinct raster and an authentication tag. Switching off reuse in the inspector rereads the page for each question. Restarting the model invalidates old records. The page file still works after restart.

The first held leaf supplied 187 regions. A second page provided a drawing. On that example, asking for the preceding, matching and following images returned positions 113, 114 and 115. Increasing the first-step log weight at 114 by 16 changed the preceding answer to 114. Resetting restored the first answer byte for byte. Reimporting its visual feature as the next question drawing also worked. The [browser check](../../../../../../research/check_stream_page_desk.py) checked all 187 crops against the scan and ten actual calls. This example illustrates the interface. The [separate evaluation](../) includes incorrect answers and failed cuts.

## How much time does reuse save?

On one CPU core we alternated a full read with reuse for the same 141 requests on three pages. The median after page preparation fell from 1.602 to 0.457 s. The median of the per-request ratios was 3.86. Including all three initial optical passes, the total was 3.67 times faster. This measures [model calls](timings.json) after segmentation, excluding browser transport. A single question can cost more with reuse enabled.

| Page length | State bytes | Preparation, s | First full call, s | Preparation and first reuse, s |
|---:|---:|---:|---:|---:|
| 187 | 489,449 | 1.718 | 2.428 | 2.127 |
| 75 | 196,345 | 1.085 | 1.400 | 1.513 |
| 153 | 400,471 | 1.025 | 1.290 | 1.521 |

Every action, stop and reply image matched. The maximum change in conditional probability was 0.00000310. Finite replay leaves open the possibility that a near tie could change an answer. All nine altered records or reordered pages were rejected. Accuracy remained 121/144 including the 20 wrong replies and three unavailable queries.

Read the [comparison plan](plan.md), [implementation](../../../../../../radial/stream_page_memory.py) and [timing program](../../../../../../research/benchmark_stream_page_memory.py). In a local installation with the private weights and book assets, use the following command. The command omits the optional local sample scans.

```sh
python -m radial.stream_desk --card evidence/stream-v1/assistant/model.json \
  --sha e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608 \
  --mixed 4b4529032531791172ba0748612b5500126a74c205b65e6167116518236a3294 \
  --match-glyphs --page-glyphs \
  --glyph-reader .local/stream-v1/handwriting/recognition/path/camera/reader.json \
  2304d140673781937e708c10c8320092fc4768db03abb3fcb01ef4e1ce842f36
```

[Hán-Nôm sources, attribution and limitations](../). Albert Errickson supplied the CC BY 4.0 annotations. EquiSymbol cropped the scans for these tests. The Vietnamese Nôm Preservation Foundation digitized the works held by the National Library of Vietnam, Thắng Nghiêm Temple and Phổ Nhân Temple. Columbia University Libraries provides digital stewardship. Earlier handwriting terms limit this model to noncommercial research.

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.
本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。
