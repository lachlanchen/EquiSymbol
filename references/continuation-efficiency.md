# Faster English continuation with the released weights

The 10,543,072-parameter English story generator took a median 586 ms per request with attention caching, compared with 3,090 ms when recomputing the entire prefix. On one CPU thread, the ratio of summed per-prompt medians was **5.19×** (paired 95% interval 5.02–5.36×). This measures warm generation from tokenization through the last decision. The median complete panel took 9.55 versus 49.92 seconds. [Registered comparison](../research/tenfold/continuation-protocol.md) · [Timings](../evidence/continuation-efficiency/times.json)

The first 16 stories from the previous 512-story panel supplied up to 64 prompt tokens each. Each run used the ordinary 40-candidate sampler, temperature 0.8, seed 23 and a 64-token output limit. Across three alternating passes all 16 continuations matched the original tokens, decoded text and stop reasons. One ended naturally and 15 reached the limit. The two implementations returned 1,022 generated tokens each. Full-vocabulary distributions had maximum total variation 0.00000191 across the panel and four edge cases. Floating-point differences can affect sampling on other prompts. [Per-prompt outputs](../evidence/continuation-efficiency/rows.json) · [Edge cases](../evidence/continuation-efficiency/fixtures.json)

Each request owns its attention keys and values. The cache held up to 6 MiB of tensors in the window tests. When the 256-position window slides, the implementation rebuilds it so the retained tokens use their correct learned absolute positions. The reported speedup applies to short continuations fitting within that window. CPU process memory, browser speed and factual or conversational competence require separate measurements. [Machine result](../evidence/continuation-efficiency/result.json) · [Language evaluation](full-stories.md)

From the project root, run the default CPU decoder and then repeat with `--decoder full` to compare outputs.

```bash
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23 --max-tokens 64
```
