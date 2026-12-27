# Commit the drawings before writing

[Plan](protocol.md) · [Responses](write.json) · [Review order](mask.json) · [Scores](result.json) · [Recount](recount.json)

The model can spend up to ten decisions on page addresses, including a stop. The same Qwen3-VL-8B then sees the page, its own selected pictures, and the question as images. It has up to 192 decisions to answer. The comparison uses exactly the editions and questions of the [mixed writer](../glyph-citations/), including all ten failed openings. The reader may already know these sources. This tests a different order of work with an additional pass and its own budget.

| Requested items | Writer | Right pair on one request /64 | With text and a natural stop /64 | Both questions with text /32 |
|---|---|---:|---:|---:|
| Script drawings | Mixed | 17 | 15 | 0 |
| Script drawings | Pictures first | 4 | 4 | 0 |
| English word fields | Mixed | 37 | 37 | 12 |
| English word fields | Pictures first | 48 | 48 | 18 |

An individual success with text requires eight alphabetic characters and the two original items in order. For English entries the pictures-first method gained nine headings and lost three. Its difference of 18.75 percentage points had a paired 95% interval from 0 to 37.5. For scripts it gained and lost none at the heading level. The test required a positive lower bound in each collection.

Only 1 of 16 illustrated script explanations and 2 of 16 word explanations on the reviewed subset combined a supported answer with the required images. Mixed writing gave 4 and 2 respectively. The same single model reviewer knew the new method and may have remembered earlier questions. These counts are exploratory. The second procedure completed 128 requests, 118 page openings and 302 row decisions in 222.17 seconds of response work on one 4090 D. The full run took 282.91 seconds. English reference pages and answers stay private.

[What changes when the model sees each caption?](../quoted-labels/)
