# Recorded execution for one pictured alphabet

A complete warm pass from 2,048 masks to nearest addresses took 6.07 ms with the 310,224-weight print encoder and 313.86 ms with the optical part of Qwen3-VL-2B-Instruct. Both used CUDA graphs on the same RTX 4090 D. That is a 51.67-fold throughput difference. A separate test of 64 individual requests gave a 15.79-fold difference. Neither reaches the [proposed hundredfold rate](protocol.md).

## Matched costs

The [measurement](freeze.json) includes all five synchronized passes of each panel. The medians below are elapsed milliseconds for a full panel. The last column records a separate pass over *all* 55,525 nonempty masks, in seconds.

| Representation | Execution | 64 single calls (ms) | 8 batches of 256 (ms) | All masks (s) |
|---|---|---:|---:|---:|
| Detached | Eager | 37.41 | 11.41 | 0.281 |
| Detached | Graph | 11.55 | 6.07 | 0.143 |
| Qwen vision | Eager | 753.23 | 320.69 | 8.671 |
| Qwen vision | Graph | 182.48 | 313.86 | 8.509 |
| Detached half | Eager | 89.17 | 13.13 | 0.331 |
| Detached half | Graph | 10.99 | 4.11 | 0.097 |

The input is already a 32 × 32 ink measurement on the GPU. Each engine copies input to static storage and writes *all* decisions into separate output storage. Both transform their inputs, run their own optical encoder, normalize and search the original 20,975 float32 keys. Ties select the earliest row. The 256-wide pass pads only the last block before trimming. Single requests have their own width-one graph. The gallery, training, camera segmentation, host transfers and any language decoder are outside the timed panels. The six engines rotate during timing.

Preparing the three width-256 graphs took 31.95, 124.45 and 25.06 ms in table order after restoration. The complete GPU worker took 41.36 seconds, reached 2.02 GiB allocated CUDA memory and recorded 8.48 kJ over a shared board interval covering all engines, validation and archiving. This does not identify the energy of an individual model. The [original comparison](../) measured ordinary eager calls without the static buffers. Those costs and quality records remain separate.

## Decision integrity

[Independent verification](result.json) found zero changes between eager and recorded execution at the same precision, for every full, batch and single decision. Both original numerical paths also reproduce their archived addresses. The half variant rounds the learned encoder weights and input to binary16 and retains float32 final normalization and retrieval. It changes 62 of 55,514 primary addresses. Fourteen changes gain an answer, five lose one, and 43 switch between wrong answers. It is faster in all measured passes but 99.8883% address agreement misses 99.9%. Its 76.35-fold batch ratio includes these changes. No default, key set or training step is selected from handwriting results.

[Lookup](../../../../../../radial/ilm/graph_lookup.py) is a fixed-width interface for arbitrary visual keys and independent encoders. The application supplies its own pictures and carries their addresses. A nearest address can be wrong for ambiguous and unfamiliar marks. Keep the original ink available. The [producer](../../../../../../research/graph_ilm_hands.py) accepts the [optical archive digest](../freeze.json). The [checker](../../../../../../research/check_ilm_graph.py) requires the new output digest, the original [grade](../result.json) and the [matrix recount](../recount.json). STUST is used for noncommercial research only under the [publisher's terms](https://scidm.nchc.org.tw/dataset/stusteecs_chinese_mnist). Images and individual results remain private.

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.
本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。
