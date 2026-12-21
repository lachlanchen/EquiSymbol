# Counting the same article in two fonts

The first [replay](https://github.com/lachlanchen/EquiSymbol/blob/90802651/research/repeated_quotation/replay.py) collected timings through the last of 32 pages and failed during aggregation. It used the correct collection, rank and font to assemble requests and a different key to check uniqueness after timing. Rank starts over in each collection. The [prior ledger](../optical-scale/ledger.jsonl.gz) has 32 distinct page hashes, eight distinct pairs of rank and font, and 32 distinct triples of collection, rank and font.

The assertion now uses the same three fields as the measurement and independent check. A test accepts a rank shared across collections and rejects a duplicate within one collection. The first attempt exited before storing a timing ledger. It used 144.887 CPU seconds. The subsequent attempt repeats all 32 pages in the original order. No answer, cutoff, operation or resampling rule changed.
