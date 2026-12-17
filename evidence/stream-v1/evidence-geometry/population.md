# Screening a second set of pages

[Plan](documents.md) · [How titles were counted](document-keys.md) · [Passages](sources.json) · [Exposure check](exposure.json) · [Request fingerprints](requests.json)

The retained sample has **714 paired questions on 357 documents**. The four portions of the benchmark are distinct from the original news and product review comparison. We retained the two questions on a document together. We prepared both printed views and the question alone before fitting any new model.

| Source | Reserved | Matched in pretraining | Surplus | Retained | Questions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reddit comments, English | 160 | 0 | 32 | 128 | 256 |
| New Wikipedia, English | 48 | 11 | 0 | 37 | 74 |
| Creative writing, Chinese | 160 | 0 | 32 | 128 | 256 |
| Creative writing, German | 80 | 0 | 16 | 64 | 128 |

**The three-collection enrollment failed.** Wikipedia contributes only 37 distinct titles. The [narrower English and Chinese comparison](document-keys.md) has 128 documents from each source and meets its size criterion. German is an exploratory transfer test. Reddit provides only a collection heading, so the unit is the individual comment. Related comments may share a thread.

Screening included earlier rosters of 256, 512, 288 and 409 documents, the supervised training requests and absence study, and 9,258,002 pretraining records. The last check examined 14,692,328,578 glyphs. Several training collections can contain the same passage. We excluded each affected page once. This check cannot rule out paraphrases or exposure in externally pretrained components.

The two independent typesettings gave different page heights on 223 documents. The question-only inputs contained zero visual tokens. The 714 sans and 714 serif comparator images yielded 281,292 and 310,926 visual positions respectively. All questions, body pixels, original annotation addresses and answer texts remain private. The [edition list](editions.json) fixes the public files by URL and hash. Screening and input preparation accessed no new model replies.
