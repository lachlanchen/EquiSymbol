# A shared subject for a column of drawings

Two dictionaries show roughly the same subject in several scripts. A small learned score integrates two optical readers across a **single vertical sequence**. The input consists only of the original pixels that passed through the [unlabelled carrier](../../../../radial/stream_folio.py), in predicted order. Neither the heading nor the prose supplies a name to the model. The name is a proposal for the column. Individual forms keep their own pixels and may have no Unicode reading.

| Single top proposal, allowing printed variants | Development /16 | Test /24 |
|---|---:|---:|
| Full column, learned coefficients | **15** | **22** |
| Last cell, same coefficients | 7 | 14 |
| Last three | 14 | 24 |
| Earlier cells alone | 11 | 15 |
| Sign network, mean | 12 | 19 |
| CTC, mean | 12 | 22 |
| Both networks, equal mean | 15 | 21 |
| Last cell, sign network | 2 | 4 |
| Last cell, CTC | 5 | 11 |
| Reversed sequence | 14 | 20 |
| Another column of the same book | 0 | 0 |

Strict primary spelling was correct for 12/16 and 18/24 with the full reader. The first five proposals contained a printed spelling for 15/16 and 24/24. In the first test gain the last form of 麓 yielded 慧 alone, then 麓 with the column. The first miss was 众 (also printed 衆), read as 粟, with 衆 second. On 磷 the model ranked 粦 ahead of 磷. The development error was 箸 read as 著. These are the original top choices. A scalar suggestion should never overwrite the pictured evidence.

The decision permits a subject suggestion for a known column. Evidence that pooling helps remains uncertain by the [registered absolute interval](../column-fit.md). Against the stronger development final-cell reader, test had nine gains and one loss. The two-sided sign probability was .0215 and the conservative 95% interval for the absolute gain extended from −6.97 to +62.09 percentage points. Ordinary averaged CTC matched the full test count. The last three alone had the best test count. Both observations warrant a separate test. Small numbers, model-based transcriptions and common layouts limit transfer.

The [fit](fit.json) used 67 pages, 32 coefficients, and 52.2 s on one CPU core including both optical passes. The two frozen readers share 10,135 candidate names, with 25,724 in their union. Every development and test column had at least one subject represented by both repertoires. No primary or printed alternative crossed partitions of this [107-page study](../names.json). The optical networks can have seen the same character elsewhere. See the [weights](model.json), [release](freeze.json), [counts and intervals](result.json), and [original question](../reading-plan.md).

The [run marginal](../../../../radial/stream_column.py) is exact over frame histories that collapse to one character. Its values agreed with CTC loss and exhaustive enumeration on [small alphabets](../../../../tests/test_stream_column.py). A sign classifier mistakes some marks with high confidence. These conditional scores provide rankings, without calibrated error guarantees.
