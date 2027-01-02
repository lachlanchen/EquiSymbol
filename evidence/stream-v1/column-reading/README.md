# Reading a service directory in two columns

**The column pass recovered 27 additional fields and lost none on the original pictures.** Exact answers with a verified source position rose from 69 to 96 of 144. The gain was 18.75 percentage points with a matched 95% interval of 12.5 to 25.0 points. The improvement came entirely from English.

[Collection](screens.json) · [Plan](protocol.md) · [Geometric rule](design.md) · [Question writer](../answer-runs/) · [All outcomes](score.json) · [Recalculation](audit.json)

## Same page, different reading order

We captured the first complete paired contact section of one Hong Kong Public Libraries branch in each of the 18 districts, in [English](https://www.hkpl.gov.hk/en/locations/libraries.html) and [Traditional Chinese](https://www.hkpl.gov.hk/tc/locations/libraries.html). Two branches inspected during development were excluded in advance. We asked for the complete address, phone, fax and email in each edition. A fifth question asked for a parking count absent from the pictured section. The [screening record](projection.json) compares all source and question texts with the fitted course. There was no question or passage match and no shared normalized run of 47 characters in the 56,748 training examples. We cannot exclude earlier language-model exposure.

The original camera follows rows. The new layout rule looks for a persistent blank gutter, checks the alignment of both margins and decides whether to finish one column before reading the other. It uses no field labels or learned parameters. The whole source is retained. We repeated both routes on a second picture formed by exchanging the complete column rectangles. The typed condition supplied the visible strings in intended order. These are related measurements at one publisher.

## Complete fields and their original locations

Each row reports exact field replies out of 72 in English and 72 in Traditional Chinese. Located requires a correct complete field and at least 80% of its nonspace mark centres inside the publisher's field box. Cards counts listings with all four fields exact out of 36. Refused counts correct empty replies to parking, also out of 36. Swaps counts one of the two numbers supplied for the other. Next compares each answer with the same field of the following branch in the same script. Small always attempts a span when feasible. Checked applies its existing support criterion. Fitted is the 4B writer with the reading update.

| View | Reader | EN | TC | Located | Cards | Refused | Swaps | Next |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original by rows | Fitted | 37 | 32 | 69 | 0 | 36 | 4 | 0 |
| Original by rows | Small | 21 | 0 | 21 | 0 | 0 | 5 | 0 |
| Original by rows | Checked | 18 | 0 | 18 | 0 | 36 | 3 | 0 |
| Original by columns | Fitted | 64 | 32 | 96 | 13 | 36 | 4 | 0 |
| Original by columns | Small | 23 | 0 | 23 | 0 | 0 | 0 | 0 |
| Original by columns | Checked | 22 | 0 | 22 | 0 | 36 | 0 | 0 |
| Exchanged by rows | Fitted | 45 | 42 | 87 | 2 | 36 | 0 | 0 |
| Exchanged by rows | Small | 18 | 0 | 18 | 0 | 0 | 5 | 0 |
| Exchanged by rows | Checked | 16 | 0 | 16 | 0 | 36 | 0 | 0 |
| Exchanged by columns | Fitted | 71 | 47 | 118 | 17 | 36 | 0 | 0 |
| Exchanged by columns | Small | 20 | 2 | 22 | 0 | 0 | 2 | 0 |
| Exchanged by columns | Checked | 20 | 2 | 22 | 0 | 36 | 0 | 0 |
| Typed in order | Fitted | 71 | 54 | — | 18 | 36 | 0 | 0 |
| Typed in order | Small | 22 | 15 | — | 0 | 0 | 0 | 0 |
| Typed in order | Checked | 22 | 15 | — | 0 | 36 | 0 | 0 |

## Where the information was lost

Each field gives **present in the observed stream / exactly returned by the fitted writer**, out of 18. Presence ignores spacing and case and need not correspond to the correct box. A writer can still fail when the full string is present.

| View | Language | Address | Phone | Fax | Email |
|---|---|---:|---:|---:|---:|
| Original by rows | EN | 2 / 0 | 18 / 18 | 18 / 12 | 7 / 7 |
| Original by rows | TC | 8 / 1 | 18 / 11 | 18 / 13 | 18 / 7 |
| Original by columns | EN | 15 / 13 | 18 / 18 | 18 / 16 | 17 / 17 |
| Original by columns | TC | 8 / 1 | 18 / 11 | 18 / 13 | 18 / 7 |
| Exchanged by rows | EN | 2 / 2 | 18 / 18 | 18 / 18 | 7 / 7 |
| Exchanged by rows | TC | 7 / 1 | 18 / 18 | 18 / 14 | 18 / 9 |
| Exchanged by columns | EN | 18 / 17 | 18 / 18 | 18 / 18 | 18 / 18 |
| Exchanged by columns | TC | 11 / 1 | 18 / 18 | 18 / 16 | 18 / 12 |
| Typed in order | EN | 18 / 17 | 18 / 18 | 18 / 18 | 18 / 18 |
| Typed in order | TC | 18 / 1 | 18 / 18 | 18 / 18 | 18 / 17 |

In English, 13 of 18 complete cards were correct after separation, compared with zero before. Every telephone number came back correctly. On the Traditional Chinese pages, the four queried fields included 18 legible email addresses and 18 legible phone numbers. Only seven emails and eleven numbers came back correctly. Four replies to the phone question gave the fax number. Even the typed Chinese input yielded only one correct address. More than optical detection is needed to explain these errors.

## Value of a separate column pass

Each contrast is columns minus rows with both editions together. Differences and 95% percentile intervals use percentage points over 10,000 draws of the 18 districts.

| Image | Outcome | Requests | Gains | Losses | Difference | Interval |
|---|---|---:|---:|---:|---:|---:|
| exchanged | exact | 144 | 31 | 0 | 21.53 | 15.97 to 27.78 |
| exchanged | located | 144 | 31 | 0 | 21.53 | 15.97 to 27.78 |
| exchanged | refused | 36 | 0 | 0 | 0.00 | 0.00 to 0.00 |
| original | exact | 144 | 27 | 0 | 18.75 | 12.50 to 25.00 |
| original | located | 144 | 27 | 0 | 18.75 | 12.50 to 25.00 |
| original | refused | 36 | 0 | 0 | 0.00 | 0.00 to 0.00 |

With the columns exchanged, correct and located fields rose from 87 to 118. The 31 gains included a small Chinese gain. The trained writer correctly declined every parking request in both layouts. The rule split only 14 of 36 original pictures and 25 of 36 exchanged ones. On the original pictures it reached 64 of 72 English fields and 32 of 72 Chinese fields. The latter falls short of half. This qualifies the layout pass as a separate option only.

## Scope and cost

The [camera run](observations.json) left 60 of 60 previous single-page cases in one piece. The [generation run](outputs.json) retained all 1,800 requests with 912 distinct saved streams. The two readers shared the same input readings. Camera preparation took 90.2 s and single-request inference including loading and storage took 462.1 s. The GPU stage used 0.017 kWh on one RTX 4090 D. No branch image, answer or contact information is reproduced here.

These are historical snapshots and the same questions repeat across branches. They do not establish performance on a different website, and they are unsuitable for looking up current contact information. The [expanded alphabet](../full-script/) tests a second reason for failure on the same photographic cells.
