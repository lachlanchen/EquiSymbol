# The same eight layers read the page and write the answer

[Use the visual writer](writing.md) · [Training](training.md) · [Test plan](protocol.md) · [Full decision](decision.json) · [Frozen outputs](outputs/freeze.json)

Sharing the reading and writing matrices recovered much of the small writer's translation loss. It also made this model a worse passage reader than its compact predecessor. We keep the larger writer and the separate page reader available. Tied is an experimental alternative for studying what the model writes.

| Comparison | Folded | Tied | Shared |
|---|---:|---:|---:|
| [WMT20 news, 1,798 sentences](translation/) | 0.1201 | 0.2311 | 0.2795 |
| [Earlier WMT19 news](translation/wmt19.json) | 0.1254 | 0.2250 | 0.2729 |
| [Exactly answered from glyphs, out of 1,024](reading.md) | 314 | 248 | — |
| Both questions right, out of 512 articles | 89 | 53 | — |
| Seconds to generate the WMT20 responses in batches | 63.40 | 55.95 | 56.66 |

News scores average sentence chrF₂ equally across English and Chinese destinations. Replies that run out of space earn zero. The clocks cover generation on one RTX 4090 D under this schedule. They do not measure the time for a user to open one page. Dashes mark missing measurements.

## Where the compact writer fails

Tied finished 859 of 996 English translations, below the required 90%. The weakness extends to sentences where both writers finished. These account for 79% of the average deficit against Shared. See the [bounds on changing capped answers](translation/). In the article test Tied gained 232 exact answers when shown the question instead of erased glyphs. Folded still led on all three visible formats. Tied cleared eight of the fourteen [skill checks](retention.json) relative to Folded. The failures included both languages of XQuAD and MLQA, the compact book condition and joint transfer to Chinese. The criteria cover differences with uncertainty, so a miss need not mean a statistically established decline.

## What the parameter count buys

In Folded, the writer repeats two causal blocks to reach eight layers. Tied has eight different layers. Each reads bidirectionally with a low-rank change and writes causally without it. [One complete image path](inventory.md) uses 21,132,480 learned values including the eye, camera, projection and speller. The [terminal check](terminal_check.json) verified the trained weights and schedule. The 34,164,584 training requests count repeated presentations, and the fit used a fixed teacher.

The parameter ratio to the 2,127,532,032-value Qwen3-VL backbone is about 1 to 101. The corresponding speed, accuracy and memory ratios do not follow. Alongside 84,529,920 learned bytes, the [inventory](decision.json) records a 9,658,624-byte palette, a 73,503,584-byte visual cache and 116,875,264 bytes of uncompressed bitmaps. Some representations serve the same marks. These sizes are separate from peak resident memory.
