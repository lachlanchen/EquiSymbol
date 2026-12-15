# What survives when the whole article is visible?

A single reader can take a question and a long visual page, align overlapping windows and return the original mark sequence. Reading a complete article still leaves two distinct problems. Locating the right paragraph does not mean the model has located the answer inside it, and a gain in one language can coincide with a loss in the other.

On 1,190 questions the jointly trained model placed 887 of its Chinese selections in the right paragraph. Only **168** had both edges right. Another 512 were in that paragraph without touching the reference at all. The [second training schedule without the consistency loss](../../glance/parallel/) did better on both languages. We retain the earlier full-page choice. No new training or answer corrections entered this comparison.

## Original locations

Each XQuAD article is shown with all its paragraphs, in one language at a time. The same 48 articles and question indices are used in both languages. The last row requires both answers to be right for the same question. A question is erased by removing its ink and its cross-field matches. The prefix reader sees only its first window. All other readers use [the same score alignment](../design.md) over the whole article. The names Shift, More and Together refer to weight sets with the same 381,666-parameter architecture.

| Input | n | Shift | More | Together | Together, prefix | Together, erased |
|---|---:|---:|---:|---:|---:|---:|
| English article |1,190|335|344|323|126|6|
| Chinese article |1,190|63|209|168|141|8|
| Both languages correct |1,190|27|91|76|28| — |

Compared with Shift, Together gained 132 Chinese answers and lost 27. The difference was 8.82 points with a paired 95% interval of 6.72 to 10.96. The corresponding difference on joint correctness was 4.12 points (2.84 to 5.42). On English, 88 gains and 100 losses gave −1.01 points (−3.61 to 1.68). The [prespecified lower limit](protocol.md) was −3. The comparison failed. Against More the intervals were −3.31 to −0.17 points in English and −5.42 to −1.48 in Chinese. The 10,000 draws resample articles, with equal weights on questions within each draw.

On questions whose admissible answer always ends beyond the prefix, Together reached 218/834 English and 30/242 Chinese. With the paragraph supplied it reached 425/1,190 and 227/1,190. On disjoint pairs of questions about one paragraph, the full-page reader got both right on 21/236 and 11/237. These are repeated evaluations of public questions. The [complete tables](result.json) include all modes, original addresses and strata in aggregate.

## Short requests on one CPU thread

Each group below contains 64 visual requests. One uses the [earlier mixed timing sample](../../intervals/), the second uses other XQuAD questions, 32 per language. The six timed sweeps follow all permutations of the models after one warm round. Values are median milliseconds per sweep. The ratios use the same 40,566,178-parameter PyTorch Pages comparator. Each request starts at the original anonymous glyphs. Camera segmentation, model restoration and optional text interpretation are outside the clock. The measured path includes thumbnails, interval search, the protected address and original output glyphs.

| Group | Pages, PyTorch | Together, PyTorch | Together, native CPU | PyTorch ratio | Native ratio |
|---|---:|---:|---:|---:|---:|
| Mixed |29,529.06|450.74|237.29|65.51×|124.45×|
| XQuAD |27,611.19|407.91|179.57|67.69×|153.76×|

Pages has 106.29 times as many learned parameters as Together. The native path includes a change of implementation. Both native ratios exceed 100, but the [previous quality comparison](../../intervals/) fails. English XQuAD on the short cohort was 297/850 against 445/850. Chinese exact counts were close at 227 versus 230 of 1,180, while mean interval overlap was 0.245 versus 0.329. These are extractive readers with different training histories. The result cannot establish a hundredfold advantage at matched quality or on a GPU.

The initial footprint check mistook packed float count for parameter count. It stopped before timing. The corrected check reconstructed the CPU image exactly from the trained weights. It contains 390,672 float32 values including 8,192 positional constants and 910 padding values, and omits 96 unused special-embedding values. The packed weights take 1,562,688 bytes, the multi-reader HTML container 6,536,313. PyTorch weight sizes were 1,526,664 and 162,264,712 bytes. The [timing record](cpu.json) includes memory and per-request percentiles. The native median per **complete article** was 28.68 ms for Together across 32 longer inputs, a separate measurement with three timed sweeps.

## Reproduction

[Original output receipt](freeze.json) · [Pixel replay](verified.json) · [Independent recount](recount.json) · [Command](../../../../../radial/quote_continuous.py)

The 142,800 returns from 9,520 input views matched their claimed source pixels. All 47,600 Shift controls and the intact and erased Together returns on 2,030 short questions matched the previous addresses and pictures. A separate program recomputed all 490 intervals and checked 3,072 timed or warmup calls. All calls reproduced the original outputs. Raw examples stay local.

```bash
python -m radial.quote_continuous --weights more \
  --question "Where does the ferry stop?" --source-file page.txt \
  --mode aligned --packet --output evidence-example
```

Supply a new output directory. Use `--source-image` for a page photograph or `--source-glyph` for one arbitrary picture. The reader always extracts 1–96 cells. Even an irrelevant page receives a selection.
