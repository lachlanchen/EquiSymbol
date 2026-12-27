# A printed caption sometimes changes the explanation

[Plan](protocol.md) · [Writer](write.json) · [Review](mask.json) · [Paired results](result.json) · [Recount](recount.json)

On 118 of 128 familiar dictionary requests the earlier [two-stage reader](../open-library/) returned an open page. It wrote two explanations for each. Every issued pair shared the source page, emitted marks, question, instructions, model and input length. Only the caption pixels beside the returned marks changed. Missing pages stayed missing.

| Collection | Caption | Supported prose /16 | Supported prose and both required originals /16 |
|---|---|---:|---:|
| Script drawings | Blank | 3 | 0 |
| Script drawings | Visible | 5 | 0 |
| Word fields | Blank | 12 | 2 |
| Word fields | Visible | 13 | 2 |

The supported-prose differences were +12.5 percentage points (95% interval −12.5 to +31.25) and +6.25 (0 to +18.75), resampling eight whole headings per collection. The full outcome had one gain and one loss for words. Neither comparison met the criterion for adding caption pixels. The original choice of pictures was held fixed. Exactly 4 of 64 script requests and 48 of 64 word requests returned both original items correctly.

One project-familiar model reader reviewed 90 distinct displays over 96 responses including the previous layout. The reader could recall some earlier answers. Reading the previous responses again changed two judgements per collection. This instability limits interpretation of small changes. Review cards and raw private pages remain local.

A preliminary replay failed before review when an import conflicted with an existing module. The next attempt stopped on a missing cap field. The replay now reads the original writer's fixed cap of 192. The issued answers and their hashes are unchanged. Generating 236 explanations on one 4090 D took 172.94 seconds with blank labels and 169.91 with visible labels, excluding setup and verification.
