# A four-byte scale for each pictured glyph

Most coordinates of a unit vector have magnitude well below one. A single signed-byte scale allocated much of the available range to values rarely observed. It [changed 20 of 1,549 answers](../) on Jason. Using the largest coordinate of each impression to set its own scale changed five. A 20,975-position index shrinks from 10,760,175 to 2,789,675 bytes, including scales and availability flags. It meets the [registered storage test](protocol.md). Search was slower on one CPU.

## What changed

Retain the exact 310,224-parameter encoder, masks, gallery order and response addresses. For a vector $x$, let $s(x)$ be the largest absolute coordinate, or one for the zero vector. Store the nearest signed byte to $127x/s(x)$, using the even byte on ties. An integer dot product multiplied by $s(k)$ ranks a key $k$ for a fixed query $q$. The common multiplier $s(q)/127^2$ enters only when reporting the score. The magnitude of any partial dot product is at most $128·127^2 = 2,064,512$. These integer sums are exact in binary32. The reader applies the reference scale in binary64. This guarantee concerns the quantized dot products. It does not imply that rounding the original vectors preserves their ordering.

| Reused panel | Observations | Original correct | Scaled correct | Winner changes | Runner-up changes | Gains / losses | Largest winner score drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| Long Cang calibration | 675 | 545 | 543 | 2 | 7 | 0 / 2 | 0.00258 |
| AR PL Kaiti | 1,326 | 1,296 | 1,296 | 0 | 10 | 0 / 0 | 0.00259 |
| Jason | 1,549 | 1,207 | 1,208 | 5 | 29 | 2 / 1 | 0.00268 |

The separate binary16 table occupied 5,390,575 bytes. It retained every winner and changed one runner-up in Kaiti and one in Jason. Any change of score or runner-up can change the decision to substitute a mark, even if the top candidate is unchanged. The reconstructed vectors need not have exactly unit norm. Their dot products can slightly exceed one. Confidence thresholds from the original table do not transfer automatically. These are the same held fonts used to diagnose the earlier method. No new claim about other typefaces or handwriting follows.

| One CPU, seconds | Query embedding | Full search | Per-vector scale | Binary16 |
|---|---:|---:|---:|---:|
| Long Cang | 0.175 | 0.109 | 0.146 | 0.109 |
| Kaiti | 0.310 | 0.229 | 0.263 | 0.232 |
| Jason | 0.395 | 0.300 | 0.371 | 0.326 |

Search reports the median of three alternating passes with resident tables. Original pictures, initial encoding, per-query packing, witness construction and peak scratch space are separate. The [test](result.json) restored all original full-precision decisions and tape hashes, then replayed each candidate and original copy packet. A [second implementation](verification.json) recomputed 74,461,250 signed products using integer reductions, checked every scaled matrix by digest and verified both winning and alternative scores. Both phases used one CPU with zero swap.

## Choose an index

From the source checkout with the optional visual weights and Torch installed, provide ordinary ILM tapes. Each column of the reference is one address. Additional rows, when present, contain aligned variants.

```python
from equisymbol import ILM
from equisymbol.compact import alphabet

model = ILM()
reference = model.stream("水木日")
observed = model.stream("木")
index = alphabet(reference, precision="scaled")
result = index.align(observed)
print(index.index_bytes, result.hits[0])
source_ink = result.original(0)
candidate_ink = result.candidate(0)
```

The [public helper](../../../../../../equisymbol/compact.py) also accepts `precision="float16"`. Use [the ordinary floating table](../../../../../../equisymbol/alphabet.py) for the default reader. A glyph without ink has no candidate. A nearest picture does not verify a reading. Keep the source available whenever the supplied alphabet might be incomplete.
