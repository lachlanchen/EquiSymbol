# Can the partner make decisions in a field we can edit?

The [transformed head](../../../radial/stream_partner_field.py) and the local [Qwen3-VL-2B-Instruct model](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) emitted exactly the same actions in all **40** calls. These are implementation checks. No answer was graded for factual accuracy. The [plan](../partner-plan.md) uses four prefix questions, four page inputs and 32 sign pictures drawn from training. Each call has a 48-step limit. The [input ledger](roster.json) and [model records](calls.json) contain digests in place of the photographs. The compact language model is independent of these weights.

With 151,936 table entries we can arrange the output in 1,187 groups of 128 orthogonal Walsh rows. Only 151,643 ordinary vocabulary items may be emitted as content. A legal word has an equal-length code and the same Euclidean distance to every other legal word. The vector of projection coefficients can still express **unequal probabilities**. The transform preserves the original score map in exact arithmetic. An individual address edit is made before choosing the next action.

We checked 114,255,872 scores at 752 observed positions against the dense reference. The maximum absolute difference was 0.0000554 after accounting for the final cast. There were 20 tied maxima, no changes of maximizer and 752 successful interventions. Every unedited action sequence also matches the stock decoder. [Full results](result.json) · [Reproduction code](../../../research/check_stream_partner.py).

| Readout | Resident tensor bytes | Median ms per timed step | Total measured seconds |
|---|---:|---:|---:|
| Original tied matrix | 4,255,064,384 | 30.50 | 23.96 |
| Explicit field | 4,877,395,776 | 31.35 | 25.35 |

The field met the preregistered latency limit. The **whole model still represents 2,127,532,032 trained parameters**, including 406,957,056 in the visual encoder. Turning a trained matrix into a frozen tensor buffer does not remove its learned information. For numerical stability the explicit implementation stores that buffer in higher precision and uses more bytes. See the [native parameter study](../symbol/README.md) for the separate comparison of lower-rank sharing.
