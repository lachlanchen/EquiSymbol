# Which mistakes can the reader fix?

[Global decision](whole-page.md) · [Training images](two-resolutions.md) · [Question scoring](protocol.md)

An error on a scanned answer might be in the selector, or the required spelling might already have disappeared from the camera's output. We can count the part that a different choice of evidence could possibly recover. For each question let $s$ be the credit given to the span returned by the reader and $m$ the best credit available **anywhere** in the same visual transcript with the same 96-glyph answer limit. A failed scan has $m=s=0$. Then

$$
1-s=(1-m)+(m-s).
$$

The first term includes detection, recognition, ordering, the single-interval restriction and any differences between the answer key and a copyable wording. The second measures the remaining loss in choosing a span. Neither identifies the cause of all errors. Measure the two terms on the same questions and keep the calibration diagnostics for supplied word boxes separate. A larger model that paraphrases answers is outside this bound.

## Exact search during training and after prediction

The [offline implementation](../../../research/document_reading/credit.py) never runs inside the reader. Compute Levenshtein distance against every reference, ignoring case and collapsing whitespace. Every pair of adjacent words contributes one blank. Trimming a leading or trailing space therefore cannot eliminate a positive match. For a target of length $m$ and a candidate of length $n$, the distance is at least $|m-n|$. The strict half-distance rule excludes $n\leq m/2$ and $n\geq 2m$. In particular a target of 192 or more normalized characters is outside the available support.

For each legal start run a [Myers bit-vector recurrence](https://doi.org/10.1145/316542.316550) until that length limit, using 64 or 128 bits depending on target length. For lengths above 128 use the ordinary scalar recurrence. Retain the numerator and denominator of the best credit. Compare by integer cross products. Keep all maximizing nonspace-bounded locations and deduplicate addresses across answers. The score and set of ties are checked against [independent enumeration](../../../tests/test_scan_credit.py) with the ordinary edit distance, including the bit-width transitions, the strict distance boundary, Unicode references, repeats and adjacent words.

Training may supervise a camera reading using its best available sites, weighted by the achievable credit. This is weak supervision. For validation, run the search on a **copy of the archived inputs and outputs only after the compared answers have been sealed**. Do not provide reference words, best locations, credit or any derived alignments to inference. Do not re-decode or replace a prediction. Report this diagnostic beside the original free scores.
