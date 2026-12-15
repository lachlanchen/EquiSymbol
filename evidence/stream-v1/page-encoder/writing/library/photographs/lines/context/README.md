# Which part of cross-print prediction transfers?

Additional printings helped the line reader. Matching the *occurrence* of a glyph did not show a reproducible gain over matching its identity. The current reader stays in use.

We continued a single 247,220-parameter reader in four ways. **Repeat** revisited the old training lines. **Print** also varied their typography. **Context** added a JEPA-style objective, predicting the same site's hidden direction from a clean reference when seeing the other printing. **Rotate** used the same targets but reassigned occurrences within each glyph identity. [Training](training.md) gives the matched inputs, realized exchanges, times, energy and state sizes. The additional objective adds no inference parameters. These four fits start from Predict, which already had representation training. Flat, an earlier control, does not share the continuation budget.

## Selecting the subject of a question

Each number counts questions whose selected output glyph matched the intended subject after optical rechecking on an RTX 4090 D. A mark can be visible in the stream and still go unselected. The pointer, book and prompt handling stayed fixed. The older panels informed the experiment. The second panel changes the wording and rendering but reuses underlying subjects. Ming was deliberately targeted. The Latin and Chinese fixed-pitch faces were withheld from this continuation, with fallback fonts permitted.

| Test condition | Predict | Flat | Repeat | Print | Context | Rotate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English regular | 251 | 238 | 253 | 252 | 253 | 253 |
| English Ming | 109 | 151 | 110 | 240 | 244 | 244 |
| Chinese regular | 248 | 223 | 248 | 248 | 248 | 248 |
| Chinese Ming | 242 | 220 | 241 | 239 | 240 | 241 |
| Second English Ming | 74 | 121 | 126 | 242 | 242 | 242 |
| Second English mono | 113 | 229 | 136 | 208 | 215 | 215 |
| Second Chinese Ming | 234 | 171 | 200 | 239 | 240 | 240 |
| Second Chinese mono | 112 | 218 | 135 | 111 | 116 | 113 |

There are 256 subjects per row. The [registered comparison](protocol.md) pairs the two new settings within subject. Differences below are percentage points, with paired 95% bootstrap intervals. These intervals describe sampling subjects with fixed models, without measuring variation across training seeds.

| First minus second | English | Chinese |
| --- | ---: | ---: |
| Print − Repeat | +36.72 [30.66, 42.77] | +2.93 [0.59, 5.27] |
| Context − Print | +1.37 [−0.39, 3.32] | +1.17 [0.39, 2.15] |
| Context − Rotate | 0.00 [0.00, 0.00] | +0.59 [0.00, 1.37] |
| Context − Flat | +20.90 [15.82, 25.59] | −6.45 [−10.16, −2.73] |

The breadth criterion passed. The occurrence and two-point criteria failed. Each of Print, Context and Rotate missed the same single release threshold. The new Chinese mono setting required 192 correct selections. Context had 253 visible subjects there but selected just 116. Flat retained 229 and selected 218. The next [placement analysis](placement/plan.md) locates where those selections went. No item-specific spelling repair enters the reader.

## Separate checks on pages and execution

On 2,048 earlier screenshots, complete record recovery was 1,837 for Predict, 1,708 Flat, 1,847 Repeat, 1,844 Print, 1,835 Context and 1,835 Rotate. On 624 paragraph pages the respective nonspace edit rates were 0.725%, 1.769%, 0.767%, 0.623%, 0.610% and 0.611%. Those are transcription checks. They do not test interpreting a paragraph or writing a new explanation.

[GPU inference](freeze.json) made 31,168 visits in 1,799.52 s on one board. The four new readers each processed 6,768 pages and the two previous readers added the second panel. [Scores](result.json) and the [independent recount](recount.json) bind the [compressed grades](grades.jsonl.gz). There was no intermediate selection.

[One-core replay](host.json) used the [fixed 86 pages](host.md) and three warm passes. It checks individual addresses and intermediate outputs as well as the end result. Floating-point execution differed across devices. The table gives exact discrete matches on the full test of a page, the number with different working stream bytes, and median elapsed seconds for the whole pass.

| Reader | All discrete fields agree | Stream differs | Seconds |
| --- | ---: | ---: | ---: |
| Predict | 74 | 3 | 4.052 |
| Flat | 52 | 22 | 6.694 |
| Repeat | 61 | 16 | 4.371 |
| Print | 64 | 2 | 4.644 |
| Context | 58 | 3 | 4.440 |
| Rotate | 78 | 0 | 3.976 |

Two Flat title outputs differed across devices. No title changed for the other five readers on this sample. Eight fresh command-line checks with Context, including runs that omitted the text projection, took 2.23–3.40 s each. With no qualifying candidate, a full CPU replacement was unnecessary. The main comparison reports GPU results.
