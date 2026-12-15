# A reversible choice at the visible output

A reader can see one mark where the printer had several options. Two identifiers may share a bitmap. In that case even a perfect scan of the answer cannot establish which identifier was chosen.

The optional record in [EquiSymbol](../../../../../../equisymbol/choices.py) retains that distinction. The pictured answer is unchanged and remains usable without the record. A copied, cropped or newly introduced picture can travel through the same stream without any name. No recorded name is an input to generation. A separate neural reader remains available as an estimate.

## Why a few bits suffice

Fix the bank, visible stream and positions that came from the bank. At position $i$ let $m_i$ be the number of bank entries with that exact height, width and RGBA array. The encoder knows the index of the row it actually printed. Let $d_i$ be its zero-based rank within that equivalence class, in bank order. The [codec](../../../../../../radial/ilm/choices.py) stores the integer

$$
R=\sum_i d_i\prod_{j<i}m_j,\qquad 0\leq R < M=\prod_i m_i .
$$

Successive remainder and quotient by $m_i$ recover the digits. Equivalently, two disjoint parts with codes $a,b$ and cardinalities $m,n$ compose as $(a+mb,mn)$. Splitting that pair by division recovers both children. Induction gives an inverse on the entire product. The [Lean proof](../../../../../../research/formal/StreamPrintChoices.lean) verifies the arithmetic. One possible entry costs zero bits. The empty product has one outcome.

There are $M$ possible histories of choices for that fixed stream if any matching address sequence is allowed. A fixed-length record distinguishing every such sequence therefore requires at least $\lceil\log_2 M\rceil$ bits. We meet this bound for the rank before byte rounding. This is a conditional, worst-case bound. A model that restricts possible histories, a variable-length code or a nonuniform distribution can change the relevant bound. File costs also include information about which cells were drawn.

The bank digest commits to the ordered byte names and image hashes. A second digest covers the visible sequence. Each packet uses a 73-byte header and 16-byte checksum. An occupancy bitmap is needed only for a mixture of known and unasserted positions. Decoding rejects changed streams, changed banks, unused ranks, inconsistent occupancy and trailing bytes. These checks detect errors. They cannot authenticate who created the file. Two edits that leave all RGBA arrays unchanged are indistinguishable from pictures alone. Use the explicit splice operation to remove the assertion at such an edit.

## Measured on the earlier 512 translations

The [protocol](protocol.md) reused the previously assessed [sentences](../external/). The [replay](freeze.json) on one RTX 4090 D exactly reproduced the 512 event logs, scores, output images, copies and stop decisions. For all 40,481 freshly printed cells, the [comparison](result.json) independently added the three factor scores for each of the 34,840 possible rows, or 1,410,358,040 comparisons. All stored indices won. There were no winner ties. An additional [CPU computation](verification.json) started from the quantized proposals. It changed no winning address or tie count. The largest absolute difference over 13,804,021 factor logits was 0.0000344 or less. No new training occurred.

| Property | Measurement |
|---|---:|
| Drawn and copied cells | 40,481 and 476 |
| Drawn cells with multiple possible names | 9,721 |
| Sum of exact rank widths, per reply | 9,946 bits |
| Ranks with per-reply byte padding | 1,495 bytes |
| Occupancy | 1,027 bytes |
| Framing and integrity | 45,568 bytes |
| Total for 512 records | 48,090 bytes |
| Selected output tokens after conversion | 20,813 |

The full packets cost 93.9 bytes per reply on average. They require the visual answer and shared dictionary. The copied cells had exact input readings on this typed panel. We do not infer that arbitrary copied photos are nameable. Whole-board energy increased by 2.80 kJ during the measured replay. The worker took 25.19 seconds and allocated up to 610,355,712 GPU bytes. All records, including unselected logits for audit, remain local.

## Symbol identity and meaning

Stopped chrF2 on the same set of responses was close to the learned reading throughout. This is a test of serialization. Preserving the chosen spelling does not improve the underlying translation. Two projections can have similar character overlap while disagreeing about individual words.

| Direction | Recorded | Change from learned reading | Change from unique inverse | Different from learned reading |
|---|---:|---:|---:|---:|
| OPUS to English | .42729 | .00000 | +.26758 | 0/128 |
| OPUS to Chinese | .17613 | −.00007 | +.03813 | 117/128 |
| FLORES to English | .32818 | .00000 | +.18772 | 0/128 |
| FLORES to Chinese | .10268 | −.00009 | +.01730 | 127/128 |

All four comparisons against the unique inverse had positive 95% lower bounds. None did against the second learned reading. On FLORES to Chinese the interval against the second reading was −.00018 to −.00002. Preserve the signs and the small magnitude. The 12 paired intervals and all byte strings were [recounted](../../../../../../research/recount_ilm_choices.py). The choice record is optional and cannot justify a translation quality claim.

## Keep an original, replace a mark

```python
from equisymbol import Folio, Glyph
from equisymbol.choices import GlyphBank

ink = Glyph(1, 1, bytes([0, 0, 0, 255]))
bank = GlyphBank([(b"one", ink), (b"two", ink)])
page = Folio((ink, ink))
record = bank.pack(page, [1, 0])
assert bank.resolve(page, record) == (b"two", b"one")
edited, saved = bank.splice(page, record, 0, 1, Folio((ink,)))
assert bank.resolve(edited, saved) == (None, b"one")
```

For the optional larger print model, add `--keep-choices` to an Address writing command. The response files then include `choices.bin` alongside the unchanged picture and event boundaries. In Python, `equisymbol.choices.writer(folder)` returns the same instrumented writer. `chosen(reply, model.pen.choice_bank)` recovers the printed choices after inference. When only the original images and record are available, `print_bank(folder).resolve(folio, packet)` needs the projection file but no writer weights. Keep the received order and exact bytes. A lossy screenshot cannot substitute for the returned sheet.
