# Teaching the reader which word to look up

The [selection](selection.json) fixed 128 illustrated families, 128
English lexical families and 141 actual search requests before this fit.
The source selection and [criteria](plan.md) remain unchanged. In a
separate [paired quotation study](../../quotation/plan.md), both titles
resolved on only 74 of 170 entries. For a descriptive check, repeat the
title lookups on those previous questions with the new reader. Also apply
the unchanged extraction networks. Keep every previous outcome. This is
a repeat after the first failure was known. A successful diagnostic
cannot replace new confirmation.

## Source status

* [MS MARCO](https://microsoft.github.io/msmarco/) supplies the
  development queries from the [ranking query archive](https://msmarco.z22.web.core.windows.net/msmarcoranking/queries.tar.gz).
  Of 101,093 questions, 2,739 met the lexical patterns, 1,348 had an
  entry, 724 remained after exclusions and 707 distinct families were
  eligible. Use 128 as specified.
* [DuReader](https://aclanthology.org/W18-2605/) supplies both original
  development collections. Of 10,000 requests, 131 met the patterns,
  17 had an entry and 13 survived the family and question exclusions
  (9 Chinese terms and 4 in Latin letters). Keep the entire small
  subset descriptive. Both archives stay local. Only question fields
  and identifiers supply observations. No answers or relevance labels
  are scored.
* The new illustrated sample consists of 63 families from the earlier
  development partition and 65 from the earlier fit partition. The
  English sample uses development families. Earlier writers may know
  the topics on the page. Keep previous and new scores separate.
  The two browser requests fall outside every evaluation count.
  The first resource admission exceeded the loader's 5 GiB limit
  before loading. The first source scan found that 水 has no entry on
  the training shelf. Record this separately from any title error.
  Only the next scan wrote the selection.

## Recipe

Train one new ink reader from the same 82,882 initial parameters and
the same physical representation as the [previous reader](../address/fit.md).
The change is how questions are formed. Retain examples of the previous
mixture. Add compositional requests for an origin, pronunciation,
definition or exact quotation. Independently vary position, separators,
explicit or implicit mention of a character, adjacent ordinary clauses,
case, fields, and competing words. Include random short fragments from
the existing OpenAssistant and BELLE training prompts as distractors.
These fragments have no answer labels. They can mention test words by
chance. Keep original source facts unmodified. Do not derive prompts from
the search queries. Filter exact held prompts and exclude all selected
families as target titles. Report the counts and any filtering.

Two requests per ordinary fit title, eight for the book and affix
groups and 24 for illustrated or single Han heads. On the old
calibration partition use two and eight respectively for ordinary and
illustrated heads. Use separate random streams for the partitions.
For calibration vary the connective vocabulary and priority of
constructions. Preserve call order and all eligible answer occurrences.
For longer-than-allowed requests count a rejection and do not resample.
The limit remains 256 glyphs including any second stream.

Reuse the [optimizer and batching](../address/fit.md) including four
epochs, seed 71643, batches of up to 256, cosine learning rate, BF16
training and FP32 validation. Check every glyph, label, batch and the
initial weights before training. Freeze each epoch and choose the lowest
development mean negative log probability, with earlier epochs winning
ties. Evaluate once on all title conditions. Check the prior methods
on the same new requests, and check old requests against archived
answers for repeatability. All training and selection follow the
[resource ceilings](plan.md).
