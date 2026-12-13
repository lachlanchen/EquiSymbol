# Follow an unnamed sign in a vertical manuscript

The [eight-row comparisons](../../../handwriting/pairing/) display
separate keys and values. A reader of a continuous manuscript encounters
neither a column of keys nor the row dividers. A useful test would be to
give it a sign from another page and ask it to copy the neighboring
picture in original ink, in either direction. If that sign is outside
the type bank, the intermediate representation is still usable.

## Source projection and separation

Follow the [page protocol](../material.md), its source terms and
[fixed groups](../inventory.json). Keep original source images,
sentences, sightings, answers, string labels, book-level keys and
per-position records private. Cite the [Hán-Nôm
release](https://huggingface.co/datasets/Aerbote88/nom-ocr-data/blob/e1a8556de738a7d3262152429594b036fc854996/README.md)
by Albert Errickson and the listed digitizers and repositories. Keep
its CC BY 4.0 attribution, mark all crops and edits as processing by
EquiSymbol, and preserve upstream terms for each work.

* For learning use the eight original training components only. Keep
  the two development components separate and use them only for
  validation. This study does not use the AncientDoc reserve.
* For evaluation keep all four test components. No access to their
  individual reference glyphs for this study until the
  [manuscript detector study](../plan.md) closes and the
  [router](../../../handwriting/pairing/routing/plan.md) is frozen.
  No refit or calibration on these four groups.
* Identify a reference by the original row and character offset. Keep
  the publisher order. Preserve original pixel rectangles, recorded as
  x, y, width and height. Use full-page RGBA identity, original boxes
  and the stored source hashes. Check that no identical training
  reference crops supply test queries or their corresponding signs
  without reporting them. Report both complete and pixel-disjoint counts.
* An eligible key is a **single** non-whitespace, non-control Unicode
  scalar with no uncertainty flag. Use literal equality for this
  supervised relation. It must occur just once in its target page
  and occur also on another page of the same book component. Retain
  uncertain and untranscribed neighbors. Require an immediate
  predecessor and successor, each physically distinct from the key
  and each other. A donor must have different pixel content from
  these three and from every crop on the target page. For CJK
  compatibility characters report accidental NFKC collisions with
  other eligible keys. Never send these labels, masks, coordinates,
  offset numbers, dictionaries or book identifiers to the model.
* Rank addresses by the SHA-256 of UTF-8
  `stream-neighbor/1/{role}/{page digest}/{offset}` using role
  `question` or `donor`. Within a component use the first eligible
  donor by rank. For evaluation take up to eight target keys per page
  by question rank. Use all retained pages and eligible pairs in the
  training inventory. Report the number of distinct donor pages,
  shared artwork, query scalars outside the 21,760-character type bank
  and the supplementary-plane stratum. These are labels for counting,
  not evidence of the exact historical identity of every drawing.
* For the proposed test the automatic detector scans the entire
  page. Section boundaries, if needed, must be fixed by the predicted
  order and a preset length, with no truncation centered on the
  requested key. A missed position counts as a failure. Report usable
  coverage separately. A second, reference-box comparison isolates
  matching and reading order. Both use the same JPEG or lossless
  source region for the question. An isolated source picture is
  available to the questioner. No marked box is supplied in the
  target image.

Require 128 distinct training keys with donors and at least four
training groups to fit on these examples. Require 64 test keys with
donors across at least three groups to grade transfer. If either gate
fails, report scope, leave the deficient arm untrained or ungraded
and do not replace missing cases. Four books support a descriptive
comparison only. Before fitting, register transformations, sample
sizes, loss, prespecified controls, stopping, outcome criteria and
resource limits. Before evaluating, seal each physical source address
and both conditions. Use one CPU core, at most 5 GiB and zero swap
within one hour per source screening phase.
