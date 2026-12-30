# Can a reader deliver evidence from a follow-up?

Use this check only for readers meeting the application criteria of the [English conversation](protocol.md) or [bilingual comparison](../shared-turns/protocol.md). All readings will start with the model selected by the respective rule. Before fitting, fix a short exercise drawn from three published results written in this project. The exercise illustrates model behaviour on an actual request for a number or name in a report. It is too small for a performance claim. The questions were written for this demonstration. The passages, keys and questions stay outside the application.

Use the **first paragraph** of the following notes in this order. Remove Markdown boldface and keep only the visible label of a link.

1. [Totals](../receipt-transfer/README.md), SHA-256 `fb6e8e28ca03286bd1c9839d7d0a52368d9e20bc2db439a3819c18de1523f69b`.
2. [Camera](../reading-reflow/README.md), `c8b1f2691f0e58d2691256945cdc5797073819772a2bdfb472cd18ab5986c2e1`.
3. [Locations](../reading-windows/README.md), `85351038d940719fbbff2b4415f0596043324e998058bd859f75aa7217402347`.

| Note | Question, in order | Expected short reading |
|---|---|---|
| Totals | How many scans were held out? | 147 |
| | How many company keys were there? | 51 |
| | How many totals did the adapted reader get right? | 109 |
| | And the five-field reader? | 66 |
| | Which year is mentioned? | 2019 |
| Camera | How many exact English answers were there before the camera change? | 30 |
| | And afterwards? | 41 |
| | Did that match the count on typed input? | yes |
| | How many refusals were correct after the change? | 71 |
| | Which reader is still the default? | Joint |
| Locations | Which language other than English was tested? | Chinese |
| | How many passages were in that language? | 128 |
| | By how many percentage points did the reader beat the previous one? | 15.23 |
| | Did it meet the criterion for automatic refusals? | no |
| | How many answerable English questions did it answer correctly? | 29 |

Run the five questions in order in one session on each page. Use explicit text, its vocabulary IDs, the anonymous glyph packet and an automatically read printed PNG. For the first three, require the same returned visible marks and decision from the same input marks. For print, use the fixed English printer in the [passage reader](../../../research/visual_reading/reserve.py). Also read every question as a picture with a printed page. Verify original evidence, question order, any history included and every returned PNG against the output stream. Record the physical source of quotes separately from learned responses, which have no such source. Report exact matches after case folding, whitespace collapse and removal of leading and trailing ASCII punctuation, keeping decimal points inside numbers. Do not change outputs on errors. Retain all fifteen attempted answers per condition. Show the first report in full, including mistakes, and disclose any earlier exposure.

Use only the local CPU release, one thread, a host limit of 9 GiB, zero swap, one hour for each audit. Check fresh command invocation and a local desktop and narrow-screen rendering of its first report. Keep the existing general model and user defaults. If no model qualifies, do not run this demonstration.
