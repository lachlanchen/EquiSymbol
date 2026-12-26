# Chinese news with two facts exchanged

[Design](protocol.md) · [Sources](sources.json) · [Panel](panel.json) · [Answers](sealed.json) · [Grade](result.json) · [Recount](recount.json) · [Local decision](contrast.md) · [Proof](../../../research/formal/FourReadings.lean) · [Calculation](contrast.json)

Plane gave the requested span on 63 of 64 questions about the printed reports. On edited copies it answered 50 correctly, with both questions correct on 20 of 32 copies. Its joint score was 19 reports out of 32. Original reached 17. **The paired interval includes a loss as well as a gain.** All four readers reached the specified absolute thresholds. None established improvement under the comparison rule.

## Reports and grades

The [1 December 2026 release of Chinese Wikinews](https://dumps.wikimedia.org/zhwikinews/20261201/) provided original passages. Of 156 dated 2026 entries, 117 were headlines, two were too short and 37 met the text rules. Repairs to the markup reader preceded question writing. Five reports repeated an event or concerned private circumstances. The remaining 32 supplied 9,419 printed characters. Screening used normalized runs of 48 characters across 32,768 local training requests. This does not exclude inherited knowledge of events or duplicated phrases.

A model familiar with the project wrote two questions for each selected report. Each short reference occurs once. Reversing the two responses in the original report changes the correct replies while retaining the same inventory of physical marks. The edited images are synthetic controls. Their statements need not be true. Questions can differ in difficulty. This is a curated sample, with limits on passage length, alphabet and references.

Exact means equal visible strings after NFC normalization and removal of outside spaces, readable and stopped naturally within 128 decisions and characters. Questions, answers and article text are private. The independent recount restored all 1,536 responses to 384 requests, the actual unedited and altered page pixels and seven paired intervals. It shared the same physical decoding software.

## Free answers

Page, Edited, No article, No question, Typed and Typed edited each count 64 answers. Both requires two correct answers from one version. All four requires both versions. Both and All four each use 32 reports.

| Reader | Page | Both | Edited | Both edited | No article | No question | All four | Typed | Typed edited | All four typed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 55 | 24 | 47 | 18 | 0 | 2 | 17 | 58 | 45 | 19 |
| Ink | 60 | 28 | 51 | 21 | 1 | 1 | 18 | 59 | 50 | 19 |
| Plane | 63 | 31 | 50 | 20 | 1 | 3 | 19 | 62 | 50 | 21 |
| Detail | 61 | 29 | 52 | 20 | 1 | 5 | 18 | 58 | 45 | 19 |

Changed correctly counts 64 question addresses at which the answer tracked both pages. Unchanged counts identical visible replies across versions. Unchanged after hit counts identical replies following a correct one on the unaltered page. The last four columns compare the all-four printed result with Original in 10,000 paired whole-report resamples, with a family of three comparisons.

| Reader | Changed correctly | Unchanged | Unchanged after hit | Gains | Losses | Change, pp | 98⅓% interval, pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 45 | 6 | 5 | — | — | — | — |
| Ink | 48 | 9 | 8 | 4 | 3 | +3.12 | -15.62 to +21.88 |
| Plane | 49 | 9 | 9 | 5 | 3 | +6.25 | -15.62 to +28.12 |
| Detail | 49 | 9 | 9 | 6 | 5 | +3.12 | -21.88 to +28.12 |

A reader needed at least 16 complete reports, at most eight correct replies in each erasure and a strictly positive adjusted lower endpoint against Original for the stronger claim. Every reader failed the earlier [development requirement](../printed-language/), so these results do not confirm that broader result.

## The first distinction

The local measure uses exactly four prompts per report and mode. At the first difference between two canonical answer paths, compare the best addresses below the two visible edges. Fit counts a positive attainable worst margin after an additive shift per question and per page version. This is a per-report upper limit for that two-edge problem, using the keys. Side requires all four unaided preferences to be correct, Path requires the winning edge to beat every rival, and Leaf requires the canonical address to win. Reached means the free answer had already emitted every earlier canonical decision on all four prompts. Off leaf counts complete successes without the specified history and winning leaf on every prompt. Leaf miss counts the reverse. Ties count reports with any tied comparison. The [calculation](contrast.json) compares integer scores at the exact scale of the stored binary logits, including the address tie rule.

| Reader | Input | Fit | Side | Path | Leaf | Reached | Exact | Off leaf | Leaf miss | Ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | visual | 32 | 24 | 20 | 19 | 31 | 17 | 0 | 1 | 0 |
| Original | typed | 32 | 22 | 20 | 19 | 32 | 19 | 1 | 1 | 1 |
| Ink | visual | 32 | 22 | 21 | 20 | 32 | 18 | 0 | 2 | 0 |
| Ink | typed | 32 | 22 | 21 | 20 | 32 | 19 | 0 | 1 | 0 |
| Plane | visual | 32 | 22 | 21 | 20 | 32 | 19 | 0 | 1 | 0 |
| Plane | typed | 32 | 22 | 21 | 20 | 32 | 21 | 1 | 0 | 0 |
| Detail | visual | 32 | 22 | 21 | 20 | 32 | 18 | 0 | 2 | 0 |
| Detail | typed | 32 | 22 | 20 | 19 | 32 | 19 | 1 | 1 | 1 |

Each reader had a positive attainable margin for all 32 reports in each input mode. Even the unaltered reader made 24 perfect local visual choices against the specified alternative but answered all four questions on only 17 reports. A wrong assignment and a failure to write a complete answer therefore need separate treatment. The proof gives the most favourable correction **with the answers known**. It does not show that the correction can be estimated from a new page. No use was made of this calculation in free generation.

## Resources

One RTX 4090 D, one CPU thread, zero process swap. The shared Qwen3-VL-8B-Instruct has 8,767,123,696 parameters. [Ink](../ink-prediction/), [Plane](../reading-rotation/) and [Detail](../visual-values/) refer to fixed fitted changes. Time is for 384 free requests or 256 diagnostic requests per reader. GPU run includes model loading and verification. Energy is for the entire board during that interval. The contrast calculation ran later, using correct histories through the first split. Neither amount includes earlier fitting. Different termination lengths and start-up costs affect the totals.

| Reader | All free (s) | GPU run (s) | Peak (GiB) | Free (kJ) | Contrast (s) | Peak (GiB) | Contrast (kJ) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 128.9 | 127.5 | 16.55 | 29.245 | 49.6 | 16.55 | 9.303 |
| Ink | 101.3 | 100.0 | 16.6 | 23.816 | 51.7 | 16.6 | 9.589 |
| Plane | 101.3 | 100.0 | 16.56 | 23.714 | 49.8 | 16.56 | 9.432 |
| Detail | 98.9 | 97.4 | 16.58 | 23.424 | 49.3 | 16.58 | 9.361 |
