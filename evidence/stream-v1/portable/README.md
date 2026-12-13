# Running the compact language model on one CPU core

The [eight-bit model](../assistant/int8.json) uses 80.8 MB of language weights and runs 2.06 times as fast as the float model during cached generation in this test. It passes the [specified limits](plan.md) for this workstation. On 26,624 supplied-history positions its highest-probability word agrees with float32 on 25,240. In free generation 104 of 128 responses agree. Use packed inference as an option when a response may change. For replay of a particular experiment use its original precision.

| Language weights | Language MB | With camera MB | Extra nats per position | Top word agreement | Prefill per s | Cached per s | 128 replies, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Float](read-full.json) | 318.24 | 354.35 | 0 | 100% | 318.9 | 18.0 | 162.8 |
| [Eight bits](read-int8.json) | 80.80 | 116.91 | .01391 | 94.80% | 356.4 | 37.0 | 92.1 |
| [Narrower float](read-slim.json) | 310.37 | 346.48 | .03722 | 89.33% | 384.9 | 19.4 | 142.5 |
| [Narrower, eight bits](read-slim8.json) | 78.82 | 114.93 | .05131 | 87.95% | 351.0 | 35.8 | 113.2 |

Decimal MB. The camera column includes the common optical assets. File sizes exclude runtimes, additional readers and the optional source library. Rates use the first 128 inputs and 32 cached steps over 13 sources, after warmup. Times sum the actual calls, whose output lengths can vary. No GPU or swap was used. The word model has 79,524,480 logical parameters, or 86,454,753 with locator and camera, at both precisions. Reducing each hidden feed-forward width from 1,728 to 1,664 subtracts 1,966,080 parameters. The [training-window projection](build.json) failed both overall loss and agreement thresholds after adaptation.

## What changed in the answers?

| Task | Inputs | Float | Eight bits |
|---|---:|---:|---:|
| Arithmetic | 16 | 11 | 12 |
| MGSM | 16 | 0 | 0 |
| XQuAD | 16 | 7 | 8 |
| MLQA with interventions | 32 | 4 | 5 |
| Earlier paired panel with interventions | 32 | 12 | 12 |
| Translation, mean stopped chrF2 | 16 | .425 | .420 |

The [selection](roster.json) mixes reading, arithmetic and translation. Exchanged passages are included in the two paired rows, with the original target. The equal-task average was .342 versus .367. The paired interval for float minus eight bits was −.0576 to +.0004. Both models stopped naturally 123 times and all outputs were well formed. This small, reused panel cannot show that the models are equivalent. Nor does it establish that quantization improves the answers. The MGSM failures survive every change in storage.

[Decision and bounds](decision.json) · [Runtime](../../../radial/stream_small.py) · [Checker](../../../research/check_stream_portable.py) · [Scorer](../../../research/choose_stream_portable.py)
