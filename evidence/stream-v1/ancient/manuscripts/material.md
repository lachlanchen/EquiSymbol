# Can a photograph become an ordered sequence of character images?

The [first column reader](../README.md) made 11,689 edits on
25,878 reference characters. Its evidence was page text. A transcription
can fail because the next mark was missed, split, read in the wrong
order, or given the wrong name. A faithful copy of the detected crop
cannot distinguish these failures. Use external material with positions
on the actual pages to measure them separately.

## Sources and exclusions

Use only the full-page configuration of Albert Errickson's
[Hán-Nôm OCR corpus](https://huggingface.co/datasets/Aerbote88/nom-ocr-data/tree/e1a8556de738a7d3262152429594b036fc854996).
Record the [source terms](https://huggingface.co/datasets/Aerbote88/nom-ocr-data/blob/e1a8556de738a7d3262152429594b036fc854996/README.md).
The annotations are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Credit the National Library of Vietnam, Thắng Nghiêm Temple in Hà Nội
and Phổ Nhân Temple in Hưng Yên for the holdings identified in the
source card, the Vietnamese Nôm Preservation Foundation for digitization
and Columbia University Libraries for digital stewardship. Preserve
available per-work source information. Some scans have other origins.
Keep images, label text, OCR alternatives, individual page hypotheses
and per-character measurements local. Publish source addresses, hashes,
the processing code and aggregates. No third-party model API.

The pages file has 130,051,181 bytes with SHA-256
`88d74e66a9d54e9fd2bd77e0617d8ca1cceceb313896669993ec82d927007dc6`.
Do not download redundant line and character files. Count all publisher
rows. Check the physical dimensions, image coordinates, labels, columns,
uncertainties, non-scalar and absent readings before selecting a method.
Identify repeated documents by publisher slug. Union slugs sharing
identical decoded page pixels or nonempty, normalized complete page
transcriptions (NFKC, drop whitespace, at least 32 characters).
Retain the earliest row for each identical decoded page in file order.
Do not drop an evaluation drawing for its spelling, suspected error,
confidence, or visual difficulty.

Use one fixed split by component. Rank by SHA-256 of UTF-8
`stream-manuscript-group/1/` followed by the lexically first member
slug. If there are at least 12 components, reserve the first
max(4, floor(N/4)) for test, the following max(2, floor(N/6)) for
development and the rest for training. If fewer, keep every component
for external assessment and train on independent material only.
A manuscript result with fewer than ten test components is descriptive.
Inspect original geometry only on training records, or on independent
sources when no training partition exists. Do not use the other OCR
engines' candidate strings for training or decoding. Geometry labels
can be meaningful without a Unicode identity.

## Other controls

Check the [vertical page annotations](https://huggingface.co/datasets/AlroWilde/vertical_annotations/tree/ebcaee0a967f64d7d3a0cfba67e66613e18abb09)
by AlroWilde (MIT, source release retained with its terms), SHA-256
`3d78dfd2bd565bb41027cc36fba674897212ba44e747ca9180a7c4876e17ea01`.
Check suitability for geometry only. Do not infer character identity
from region annotations or use this source for a transfer claim.
Exclude any material matching another benchmark, including near copies
detected before training. No weights may be trained on
[AncientDoc](https://aclanthology.org/2026.findings-acl.1438/),
including its development scans. Its last 24 reserved groups remain
closed during the inventory. Retain all previous comparisons.

Before fitting fix the actual targets, controls, new projections,
error intervals, failure action and deployment criteria. The inventory
uses one CPU with at most 5 GiB and no swap for one hour per phase.
Material availability is a separate question from model performance.
