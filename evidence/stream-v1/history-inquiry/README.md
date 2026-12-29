# A question, a sequence of drawings and a fact

The reader has to find the entry, return its historical drawings in order and answer a short question from that page. Searching the chosen volume with the picture of the question worked best. It returned **40 complete results in 48 attempts**. In 37 the printed labels also matched the annotations. This route uses a pretrained 2B image encoder to find a page, the project's column reader to return original ink and a pretrained 8B visual writer to answer. No language model draws the historical forms.

| Page choice | Page | Ordered drawings | Short answer | All three | With labels |
|---|---:|---:|---:|---:|---:|
| Heading | 33 | 30 | 34 | 30 | 28 |
| Context | 22 | 20 | 22 | 20 | 17 |
| Joint | 34 | 31 | 34 | 31 | 29 |
| Pictured | 45 | 41 | 43 | 40 | 37 |
| Given page | 48 | 43 | 46 | 42 | 39 |
| Exchanged page | 0 | 0 | 1 | 0 | 0 |

Each denominator includes all 48 questions. The drawing criterion requires the intended page and the annotated number and order of boxes, each with intersection over union at least 0.5. The fact must end naturally and match a complete accepted short form after normalization. A right word can occur on another page. The stricter final column requires the stage labels as well. For search alone, changing the typeface gave 46 correct pages with Pictured. Giving Heading just the subject gave 42 pages and 39 series.

The proposed joint score added one complete answer to Heading and lost none. Its paired 95% interval was 0 to 6.25 percentage points. It gained 22.92 points over Context (4.17 to 43.75) but missed the [predeclared criterion](protocol.md) against Heading. The single-character default stays in use. Pictured gained ten answers over Joint and lost one (6.25 to 31.25 points). The gain on facts for Given against Exchanged was 93.75 points (85.42 to 100). We resampled openings within volume, preserving the paired methods. These limits describe this selection of pages.

Pictured returned both drawings and fact in 21 and 19 of 24 openings by volume, 26 of 32 Chinese questions and 14 of 16 English questions. Its median recorded model time was 1.98 seconds per request and the 95th percentile 2.41 seconds, with repeated views charged to each route. This excludes browser delivery. A project author familiar with both volumes annotated the openings and wrote the questions in advance. The books were familiar, model pretraining exposure is unknown, and this sample cannot establish accuracy on other books, independent readers or unrestricted historical explanations.

[Search rule and proof](method.md) · [Source selection](reservation.json) · [Question commitments](questions.json) · [Native returns](write.json) · [Pixel verification](seal.json) · [Results](result.json) · [Recount](check.json)

The verifier originally compared two pixel hashes with different dimension headers. The corrected check verifies both conventions on the same rerendered page and checks the stored PNG. It reused all existing outputs. Questions, original page imagery, reference spellings and generated answers stay local.
