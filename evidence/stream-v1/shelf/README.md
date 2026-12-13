# What a lookup can show

[Two questions about one entry](answers/) separate opening the right page from extracting the right fact.

The [training library](../documents/library.json) holds 1,029,608 private records. Of these, 10,154 have no headword and 74 have an unsuitable title. The [indexer](../../../research/stream_shelf.py) groups the other 1,019,380 by normalized title, takes distinct sources before variants, and keeps up to 544 tokens per page. Six normalized titles had no eligible field. This produces 484,756 pages in a 212,910,080-byte read-only index. The [inventory](fit.json) lists counts for every edition.

A [request](../../../radial/stream_shelf.py) carries a headword and the fixed view name `entry`. All questions about a given normalized head see identical evidence. Field numbers refer to original source records. Titles which differ by case or Unicode compatibility can share a key, so the page preserves differing title spellings. Entries include historical hypotheses and conflicting senses. Source attribution establishes where a reading came from and cannot resolve scholarly disagreement.

The [independent audit](../../../research/verify_stream_shelf.py) traced 985,423 sections and all 2,069,273 displayed fields to the original training partition. It verified the displayed value of each unabridged field and the exact prefix of each of 6,124 shortened fields. The [record](check.json) also covers 24,308 historical images for 12,468 headwords. The reader returns at most one attested image per recorded stage, skipping disputed stage labels. The images are drawn from the existing training archive. Packing the decoded pixels again recovered the original bytes in every case.

The median of 11,824 sampled warm lookups was 49.2 microseconds, with a 95th percentile of 76.5 microseconds. This excludes opening and hashing the index, image decoding and model execution. [The experiment](../lexicon-plan.md) separates selecting an address, retrieving a source and independently generating an answer. The current audit measures the middle step only.
