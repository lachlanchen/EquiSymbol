# A telephone number and an address on the same screen

[Design](protocol.md) · [One session](lists.md) · [Captured screens](capture.json) · [Questions](panel.json) · [Reader](emit.json) · [Measurements](grade.json) · [Recount](check.json) · [Code](../../../research/service_rows/)

Ask a page returned the complete telephone number and address with matching source glyphs for 12 of 45 English venues and 22 of 45 Traditional Chinese venues. In a transcription the same questions yielded 20 and 42 successes. The service directory remains a task for manual checking. Neither reader met the criterion of 80% in each language.

## The task

These 22 pictures show consecutive entries in the Hong Kong Leisure and Cultural Services Department’s [English](https://www.lcsd.gov.hk/en/swimhandbook/psp.html) and [Traditional Chinese](https://www.lcsd.gov.hk/tc/swimhandbook/psp.html) swimming pool directories. We retained all 45 venue rows in each language, including wrapped names and addresses. We used the publisher’s page styles in Chromium at 1,366 CSS pixels and twice the resolution. We captured whole groups of two to five rows with their three columns. The presented pictures contained no questions, added headings or annotations. We retained the two language versions of the same locations. They are correlated observations.

Each question names the venue. The primary score requires two independently requested replies, both complete and both supported by the correct source cells. For a phone number all digits must agree, in order, with no extra digits. For an address the entire text must agree after Unicode NFKC and removal of whitespace. For a picture every nonspace mark in the cited interval must lie by its centre in the requested cell, with a tolerance of two CSS pixels. For the typed comparison we require the exact source range. The stored citation must reproduce both the original and interpreted glyphs. The application [converts line breaks to spaces](transcription.md) when it reads the transcription.

## Results by venue

| Language | Input | Reader | Rows | Both correct | Both located | Both read | Both together | Absent | Refused |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | screen | Quick quote | 45 | 0 | 0 | 43 | 34 | 11 | 0 |
| English | screen | Ask a page | 45 | 12 | 12 | 43 | 34 | 11 | 11 |
| English | typed | Quick quote | 45 | 5 | 5 | 45 | 45 | — | — |
| English | typed | Ask a page | 45 | 20 | 20 | 45 | 45 | — | — |
| Traditional Chinese | screen | Quick quote | 45 | 0 | 0 | 25 | 25 | 11 | 0 |
| Traditional Chinese | screen | Ask a page | 45 | 22 | 22 | 25 | 25 | 11 | 11 |
| Traditional Chinese | typed | Quick quote | 45 | 0 | 0 | 45 | 45 | — | — |
| Traditional Chinese | typed | Ask a page | 45 | 42 | 42 | 45 | 45 | — | — |

Both read checks whether the interpreted glyphs in each cell yield the target when read in the recorded order. Both together additionally requires no intervening nonspace glyph from another cell. These diagnostic checks use the publisher’s cell boundaries, which neither reader receives. A number or address can sometimes be quoted correctly from a partly damaged cell.

The question changes the kind of error. In the [post hoc diagnosis](diagnosis.json), 22 of the 24 wrong English phone replies on screenshots were shorter strings taken from the requested number. The other two were refusals. On a transcription the reader still shortened 19 numbers. In contrast, ten of the 22 incorrect English address replies on screenshots contained the requested address and extra material. Only 34 of the 45 English venue rows kept both fields intact and contiguous in the glyph stream.

## Individual requests

| Language | Input | Reader | Field | Correct | Located | Literal | Normalized | Right cell | Other value | Other row | Declined | Read | Together |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | screen | Quick quote | phone | 10 | 10 | 10 | 10 | 11 | 2 | 9 | 0 | 44 | 44 |
| English | screen | Quick quote | address | 4 | 4 | 4 | 4 | 36 | 0 | 3 | 0 | 43 | 34 |
| English | screen | Ask a page | phone | 21 | 21 | 21 | 21 | 43 | 0 | 0 | 2 | 44 | 44 |
| English | screen | Ask a page | address | 23 | 23 | 23 | 23 | 26 | 0 | 0 | 2 | 43 | 34 |
| English | typed | Quick quote | phone | 14 | 14 | 14 | 14 | 14 | 3 | 5 | 0 | 45 | 45 |
| English | typed | Quick quote | address | 10 | 10 | 10 | 10 | 10 | 0 | 1 | 0 | 45 | 45 |
| English | typed | Ask a page | phone | 26 | 26 | 26 | 26 | 26 | 0 | 0 | 0 | 45 | 45 |
| English | typed | Ask a page | address | 30 | 30 | 29 | 30 | 30 | 1 | 1 | 0 | 45 | 45 |
| Traditional Chinese | screen | Quick quote | phone | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 45 | 45 |
| Traditional Chinese | screen | Quick quote | address | 4 | 4 | 4 | 4 | 9 | 0 | 0 | 0 | 25 | 25 |
| Traditional Chinese | screen | Ask a page | phone | 41 | 41 | 41 | 41 | 43 | 0 | 0 | 2 | 45 | 45 |
| Traditional Chinese | screen | Ask a page | address | 24 | 24 | 24 | 24 | 42 | 1 | 1 | 1 | 25 | 25 |
| Traditional Chinese | typed | Quick quote | phone | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 45 | 45 |
| Traditional Chinese | typed | Quick quote | address | 12 | 12 | 12 | 12 | 12 | 0 | 0 | 0 | 45 | 45 |
| Traditional Chinese | typed | Ask a page | phone | 43 | 43 | 43 | 43 | 43 | 0 | 0 | 0 | 45 | 45 |
| Traditional Chinese | typed | Ask a page | address | 44 | 44 | 44 | 44 | 44 | 1 | 1 | 0 | 45 | 45 |

Each row of this table represents 45 questions. Literal compares the original codepoints. Normalized applies NFKC and strips whitespace for both fields. Right cell measures where the reply came from independently of the answer, and Other row requires all the selected marks to fall in a single cell of another row. Other value counts wrong answers that match another value in the same column. Declined counts explicit refusals on answerable questions.

The Traditional Chinese screenshots expose a different loss. The interpreted glyphs yielded 25 of 45 complete address cells using the publisher’s boundaries. A character alignment found six replacements of 道 by α and six by ò. That one recurring optical error warrants a check of shape recognition across the alphabet. The transcribed rows yielded 44 complete addresses with evidence.

Ask a page declined all 22 questions about names that were missing from the picture. Quick quote declined none. The data suggest two tests on new directories. The reader should infer which marks form a whole cell before choosing its boundaries, and the visual reader should preserve similar printed forms across different fonts. These screens are now development data.

## Checks and cost

One open workspace handled two lists of 382 requests. It initialized the writer once, returned 735 answers and supplied 735 citations. The reader used 601.26 seconds including setup, writing and saving, with 9.59 GiB of peak allocated GPU memory. The enclosing process group used 647.77 seconds including independent disk readback. The measurement uses the shared Qwen3-4B-Instruct-2507 weights for Ask a page. Quick quote uses the smaller reader. No fitting used these screens.

An independent traversal of the HTML and replay of 735 citations confirmed the primary endpoint and the count for each screen. The [original capture record](source.json) preserves page and stylesheet addresses and retrieval times. Images and requests remain local. This test concerns the recorded screens. For current details consult the publisher.

| Stage | Wall s | CPU s | Host GiB |
| --- | ---: | ---: | ---: |
| [source](source.json) | 9.08 | 0.10 | 0.07 |
| [capture](capture.json) | 3.28 | 0.34 | 0.73 |
| [panel](panel.json) | 0.03 | 0.01 | 0.04 |
| [emit](emit.json) | 647.77 | 210.71 | 6.89 |
| [grade](grade.json) | 16.91 | 16.90 | 0.42 |
| [check](check.json) | 3.44 | 3.44 | 0.38 |
