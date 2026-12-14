# What a first symbol can reveal

A character can span two token boundaries. A token can cover several characters. The [native reader](../../../../../radial/stream_glyph_states.py) aligns both directions through byte ownership. For a glyph with m bytes, its contextual vector is the sum of the m states owning those bytes divided by m. This gives every mark one vector. Adding a constant displacement to all contributing states adds that displacement just once.

The second observation asks what probability the decoder gives to spelling part of the page in its first token. It includes every dictionary entry whose bytes begin with a prefix of the estimated reading. It also records the smaller probability of completing that spelling in a single token. The longer-prefix events nest. Summing them would count the same token repeatedly. Their difference gives the probability mass lost on extension. It includes tokens that finish and those that continue with some other byte.

## Computation

Sort the ordinary vocabulary lexicographically by bytes. For a given prefix, all matching entries occupy a contiguous half-open interval [l, r). If C(j) sums the first j probabilities, the requested mass is C(r) − C(l). An initial space is tested separately. Controls stay in the denominator. Summing several matching tokens can reverse the ranking of the most likely single entries. The [implementation](../../../../../radial/stream_first_symbol.py) accumulates in double precision. If each cumulative read has absolute error at most ε, the difference has error at most 2ε. A very small probability can still have a large log error. The reader clips at 255 eighths of a bit.

The [Lean statements](../../../../../research/formal/StreamFirstToken.lean) give the mass identities for the interval supplied to the algorithm, its absolute error propagation, byte translation and the tie limitation below. The [kernel record](../../../theory/stream-first-token.json) covers nine declarations. The [numerical check](observations.json) enumerated vocabulary prefixes directly for two training requests. The largest absolute discrepancy in the first-symbol features was below 2.3 × 10⁻⁸. Attention for the 44,346,941 training positions matched the earlier measurements byte for byte.

## A limitation for repeated text

Within a single window two positions with the same eight following bytes, counting the byte at the position itself, give the same prefix queries. At field ends the available lengths must match too. With a shared decoder distribution, any deterministic score using only this local row ties. Earliest-maximum selection then excludes the later occurrence. This argument does not bound a selector that also sees position, attention, residual states or other observations. A zero prefix mass also says nothing about spellings that require multiple output tokens.
