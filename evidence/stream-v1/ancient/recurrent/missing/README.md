# When a glyph has no entry

Two printings of the same ideograph can be close to each other and to an entirely different character. This experiment asks when it is safe to exchange an input picture for the corresponding one in a reference album. If the match is uncertain, an extra address returns the original RGBA glyph. This is a lossless fallback for writing.

[Try the album](../../../../../models/glyph-stream/reading/stencils/) · [Protocol](design.md) · [Sampling argument](proof.md) · [All counts](result.json) · [Per-print decisions](outcomes.jsonl.gz)

## A gap hidden by full coverage

On [the complete album](../) the 8,004-parameter encoder matched more than 98% of queries. With missing entries, the primary cutoff let it recover **both prints for 414 of 801 present identities**. The 908,352-parameter encoder recovered 727. We keep that larger model for this particular album. The compact encoder remains useful when coverage is assured.

| Encoder at the registered 2% setting | Both correct | Exactly one correct | Neither replaced | Any wrong, entry present | Any wrong, entry absent |
|---|---:|---:|---:|---:|---:|
| Earlier | 727 | 36 | 38 | 0/801 | 4/648 |
| Compact | 414 | 194 | 193 | 0/801 | 3/648 |
| Normalized pixels | 92 | 242 | 467 | 0/801 | 3/648 |

The earlier encoder passed all three requirements of at least 80% correct on both prints, no more than 1% with a wrong replacement when present and no more than 2% when absent. The compact encoder lost 314 successes and gained one against it, a difference of −39.08 percentage points (95% paired interval −42.57 to −35.71). It gained 343 and lost 21 against pixels (+40.20 points, 36.45 to 43.95). We sampled identities 10,000 times in the paired bootstrap with PCG64 seed 20270201.

Forcing a decision made both prints correct on 801, 796 and 637 present identities respectively, but misidentified all 648 missing identities for all three encoders. Moving to the predeclared 5% ratio setting raised the compact count to 672. This also made wrong replacements on 16 absent identities, above the primary limit. All operating points, including the separate cosine cutoffs, remain in the results.

## How a picture stays available

One HanaMin picture represents each of the first 801 identities in a fixed hash order. Google Noto Sans CJK and Noto Serif CJK ExtraLight HK supplied the two queries. The query and reference pixels are anonymous during matching. Let $s_1,s_2$ be the two largest cosine scores and $g=s_1-s_2$. We admit a unique winner only if $g/(g+\max(1-s_1,2^{-20}))$ exceeds the cutoff. A failure leaves the input at its original position. Addresses 0–800 select the reference bank and 801 selects that same-position source. Decoding precedes retrieval. Copying a question glyph receives no recognition credit.

Of 1,456 missing identities, a [random draw](draw.json) allocated 808 to calibration and 648 to assessment. The primary cutoff is the fourth largest calibration score, using the larger score of the two prints for each identity. This produced cutoffs 0.65469 and 0.63710 for the two learned models. For any fixed list of these scores, counting the possible positions of the calibration identities [bounds the probability](bound.json) of any violation across the six score lists and three requested levels by 0.047028. This probability is over the sampling design, conditional on those two prints and the lists being fixed independently of the allocation. The bound says nothing about a different album, arbitrary photographs or new handwriting.

## What went wrong

[The example](../../../../../models/glyph-stream/reading/stencils/sample.png) has two columns and five rows. The rows are the sorted union of the first success and first failure for each learned model, separately for represented and omitted assessment identities. Rows 1–3 have entries. Rows 4–5 have none. In the last row the full encoder replaces both unseen prints with the wrong reference, number 681 in zero-based order. The compact encoder makes the same mistake on the first print. This is why the source, the returned strip and the proposed neighbour remain separately accessible.

The [packet replay](freeze.json) verified all 94,794 returns on 42 image planes. The [album builder](../../../../../research/package_stencil_album.py) recomputed every threshold, decision, contrast and interval from the [original nearest two scores](optics.jsonl.gz). Its [receipt](album.json) fixes the row order. Two [fresh command calls](replay.json) read the actual 801-entry page, decoded each address by independent parity sums and recovered the same answer, question and neighbour from the PNG sheets, HTML and EQG. The compact cutoff was used only for replay. [Code](../../../../../research/replay_stencil_album.py) · [Command options](command.md)
