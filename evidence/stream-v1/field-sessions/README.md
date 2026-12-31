# Asking a second time with the glyphs alone

[Plan](protocol.md) · [Session receipts](result.json) · [Pixel comparison](../../../research/field_sessions/audit.py) · [Recount](comparison.json) · [Reader](../one-field/)

All 512 sessions returned the same visible decision for the initial question, the same question as unnamed marks, and the repeated question. In three sessions that decision differed from the earlier one-shot interface. **The full equivalence criterion failed.**

Each session starts with a fresh page. The program chooses a camera without being told which kind of page it received. After the first question, we remove labels from the model’s representation of the same question and supply only its ordered glyphs. We then repeat the initial request. The reference here is the model’s first timed reply in the [one-shot measurement](../one-field/result.json). A wrong answer can agree exactly.

| Question | Requests | No result | Picture | Also spelled | Unnamed picture | Matching decision and marks |
|---|---:|---:|---:|---:|---:|---:|
| Original question | 512 | 0 | 512 | 508 | 4 | 509 |
| Marks alone | 512 | 0 | 512 | 508 | 4 | 509 |
| Original again | 512 | 0 | 512 | 508 | 4 | 509 |

Matching requires the same camera, decision, position, stop and spelling status. For a selection it also requires that the original crop and the model’s proposed reading survive reconstruction from the returned pictures. The tests check named packets where available and record unnamed drawings separately. An unchanged absence counts only as a consistent decision.

All 256 scans and 128 sans-serif trials agreed with the earlier interface. Three of 128 serif trials differed in both endpoints, locations, spelling, and the two output streams. The differences were already present on the first question and persisted after the interruption. Four responses at each step included a drawing without a complete spelling. All returned selections matched their own session’s original and working layers. We retain the one-shot answer as the original result.

## Boundaries

The comparison drops posterior scores, so this check does not assess probability drift. The 512 sessions use 256 scan requests and 128 paragraph requests in each of two fonts. These are repeated inputs from the timing study. The model has 21,265,143 parameters. The process took 270.8 seconds on one RTX 4090 D, including checks. It used 395.8 MiB of peak allocated GPU memory. These measurements cover a verification job with file handling. They do not estimate interactive latency.

[Retaining the detector state](../retained-field/) recovered two of these three differences. The remaining paragraph also changed on a fresh single request.
