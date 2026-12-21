# Agreement on a word and agreement on the way it is printed

[Original decisions](../checked-answers/) · [Plan](protocol.md) · [Counts and paired intervals](result.json) · [Independent check](recount.json)

On a photograph of a sign, an instruction to name the street might be answered in capitals or in the ordinary typography of a sentence. These can be two renderings of the same answer. In a part number, capitals might be essential. How often did the reader refer an answer for review just because of the writing?

We revisited [5,000 questions](../ink-prediction/) with the original scores already known. Each question was printed and typed, with exactly the same photograph in view. Each version of the question required the same complete answer from at least two of the three readers. The first decision at which agreement occurred was final. The output was always an original glyph sequence.

## What the comparison discards

The earlier requirement of identical text and identical displayed glyphs yielded 1,274 answers. Keeping only text, composing Unicode, trimming the edges and combining runs of whitespace added no answers at any of the four steps. Comparing ASCII capitals and their lower-case counterparts alike after these steps admitted another **2,421**. Of those, 2,039 received full credit, 256 partial credit and 126 none. A further 1,305 remained unresolved. All earlier decisions survived. This is an ordered comparison. It does not separate case changes alone from case changes accompanied by other differences.

No two members of an accepted class had different reference credit here. The human-agreement scorer itself ignores letter case. Uniform scores give no evidence that the typographic differences are unimportant on tasks that depend on case.

## A second read with one set of weights

Rule | Calls | Actions | Issued | Credit | Zero | Value | Equal cost
---|---:|---:|---:|---:|---:|---:|---:
Original, type | 5000 | 19665 | 4995 | 83.48 | 11.55 | 0.1740 | 0.6690
Strict | 21410 | 87837 | 1274 | 89.18 | 7.69 | 0.1169 | 0.1996
Six | 30000 | 121468 | 3695 | 90.35 | 6.06 | 0.3826 | 0.5964
Original twice | 10000 | 43104 | 3675 | 90.49 | 5.85 | 0.3856 | 0.5952
Answer twice | 10000 | 39042 | 3684 | 90.10 | 6.27 | 0.3721 | 0.5909
Ink twice | 10000 | 39322 | 3711 | 90.20 | 6.14 | 0.3786 | 0.5968
Shuffle twice | 10000 | 39367 | 3702 | 90.34 | 6.10 | 0.3829 | 0.5974
Mixed | 10000 | 40202 | 3831 | 90.60 | 5.79 | 0.4062 | 0.6222

The first row is Original with the question supplied as type. Strict uses the [earlier decision](../checked-answers/) with early stopping. Six uses every reading and the final comparison above. The next four rows ask a single version to agree with itself on print and type. Mixed uses Ink with print and Original with type. The two-read rules show the complete typed reply when accepted. Credit and Zero are percentages of replies issued. Actions include endings.

Value assigns $5s-4$ for issuing a reply with agreement score $s$ and zero for referral. Equal cost assigns $2s-1$. Both average over every request. At fourfold cost, Original twice earned 0.2116 more than Original reading only type (95% limits 0.1787 to 0.2458) and 0.2687 more than Strict (0.2392 to 0.2980). Its advantage of 0.0030 over Six was uncertain (−0.0209 to 0.0266). At equal cost, the single typed read had higher value than any of the two-read rules. Intervals use 10,000 paired resamples of the 3,166 original photographs.

Original twice issued 73.50% of answers. Of the 3,675, 215 earned no credit (5.85%, with 95% limits 5.07 to 6.66%). The upper limit exceeds the required 5%. The display therefore keeps both visible forms available for inspection in the [existing comparison](../../../equisymbol/check_answer.py). No automatic release rule changed. These are decisions on stored replies. They do not measure latency or energy.
