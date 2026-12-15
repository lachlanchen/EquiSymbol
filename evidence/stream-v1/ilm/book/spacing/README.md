# Which distance repeats across the page?

The strongest repeat on a printed page can follow paragraphs. An estimate from the gaps between adjacent dense runs resolved one such failure on a Japanese page and found the lines of the [reading list](../address/portable/). The reader still missed the dates on that list. **The full acceptance check failed.** Keep the earlier [book reader](../) as the default. The second estimate is available as `radial.ilm.spacing.SpacedInput` and as the alternate view of the [browser demonstration](https://lachlan.lazying.art/EquiSymbol/address.html?lang=en&key=pixels).

## Which cuts changed?

We reconstructed both views on every earlier page and checked each against the stored original before comparing the cuts. A centre counts as isolated when at least one crop contains it alone. A missing centre lies outside every crop. These are properties of the geometry, with no reading or transcription involved.

| Material | Pages | Changed | Isolated centres, original → local spacing | Missing, original → local |
|---|---:|---:|---:|---:|
| English development | 32 | 0 | 53,655 → 53,655 | 0 → 0 |
| English test | 33 | 0 | 61,711 → 61,711 | 0 → 0 |
| Japanese development | 34 | 0 | 3,748 → 3,748 | 1 → 1 |
| Japanese test | 68 | 1 | 7,291 → 7,386 | 2 → 2 |
| Chinese horizontal | 60 | 0 | 2,251 → 2,251 | 0 → 0 |
| Chinese vertical | 60 | 0 | 3,056 → 3,056 | 5 → 5 |

The table uses the phase view specified in the [protocol](protocol.md). For the only changed photograph, identified by digest `5e5ddc75…`, ten neighbouring gaps supported a pitch of 134.5 pixels against the earlier 403. The number of crops rose from 15 to 98. Of 98 measured centres, 2 had been isolated and 95 had appeared only in merged crops. The new cuts isolated 97, with one still missing. The second, rate-based view isolated 97 instead of one **but lost one centre**. Its omission count on Japanese test rose from zero to one. The tables of both views are in the [page ledger](rows.jsonl.gz).

The 65 [address inputs](../address/) checked separately had identical cuts throughout, so their original address scores stand. These overlap the English material above. The authored reading list went from 14 to 2,013 phase cuts. Its complete heading-and-year count stayed at 0/12, with the absent subject declined both times. The subjects *pixels* and *retrieval* were found, but each selected year covered only three cells. The [original returned addresses](../address/portable/example.json) show the distinction between fixing the cuts and selecting the complete answer.

The [replay](../../../../../research/check_ilm_spacing.py) took 152.64 seconds on one CPU with a 5 GiB limit, a 1,069,412,352-byte cgroup peak and zero swap. There was no fitting. [Inputs, checks and totals](result.json).
