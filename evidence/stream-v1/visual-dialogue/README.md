# Reading a printed question and writing a visible answer

[Local interface](interface.md) · [Design](protocol.md) · [Training](method.md) · [Geometry](geometry.md) · [Full results](result.json) · [Independent recount](controls.json) · [One request at a time](single.json)

On 256 pages with two questions apiece, the original model answered both questions exactly on **0 pages**. After training on photographed and typed requests, it answered both on **75**. Adding a prediction of how an image pair changes the last prompt state raised that count to **77**. The paired interval for the extra two pages spans zero. Chinese-to-English translation deteriorated after both updates. Neither meets the full [decision rule](protocol.md).

These numbers measure the task as presented. The image-only request and greedy decoding make the starting point different from ordinary typed use of [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203). The same visual answer path applies in all three conditions. A passage requires two distinct, voluntarily stopped answers with the original wording. For a dictionary page the intended entry is already visible. [Finding the entry](../visual-library/) is a separate operation.

| Both inputs pictured | Original | Answer training | Answer and prediction |
|---|---:|---:|---:|
| English passages, both answers /128 | 0 | 61 | 63 |
| Chinese passages, both answers /128 | 0 | 14 | 14 |
| All passage questions /512 | 7 | 250 | 250 |
| Dictionary entries, both answers /64 | 0 | 39 | 39 |
| All dictionary questions /128 | 0 | 96 | 97 |
| WMT22 English to Chinese, mean chrF2 /178 | .1787 | .3281 | .3306 |
| WMT22 Chinese to English, mean chrF2 /251 | .4331 | .4002 | .4064 |
| Chart test /24 | 0 | 18 | 18 |
| Science test /24 | 5 | 20 | 20 |
| Chart validation /24 | 0 | 14 | 14 |
| Science validation /24 | 5 | 19 | 19 |

The prediction update gained 30.1 percentage points on passage pairs over the original (95% paired interval 24.6 to 35.9) and 0.8 over ordinary answer training (−1.6 to 3.1). Of its 77 complete pages, 74 had two distinct answers that both lost credit when the source was exchanged. The corresponding dictionary count was 22 of 39. This second test is stricter because a replacement may carry a shared answer. With the original source and a typed question, the prediction update answered both on 76 of the 256 passages.

For [WMT22](https://aclanthology.org/2022.wmt-1.1/) the prediction update gained .1520 (.1172 to .1886) going into Chinese. In the reverse direction it lost .0268 (difference −.0482 to −.0043). Replacing the source reduced mean scores. Stronger source dependence does not establish translation accuracy. Exposure of the pretrained model to public benchmarks is unknown.

## What changed inside the model

The base has 2,127,532,032 learned values. Each [update](../../../equisymbol/visual_dialogue/network.py) trains 6,225,920 additional values in the last ten language blocks. Each saw the same [32,768 examples](training.json), with 25,764 photographed requests and the same 589,192 supervised positions. Both trained for 2,048 steps, starting from the same weights. A [joint embedding prediction](https://arxiv.org/abs/2301.08243) term in one run matches the difference between two visual states to a difference obtained by presenting their available text to the frozen backbone. That teacher receives no answer and is absent at inference. The paired prediction loss fell, but the passage comparison above does not establish a benefit from this auxiliary objective.

The visual output uses the pretrained scores to choose a path of marks. The model reads physical marks and boundaries back into feedback addresses. Each visible answer also has an EquiSymbol packet. This preserves an intermediate image stream. Neither the temporary spelling path nor the packet eliminates the pretrained vocabulary or demonstrates a smaller backbone.

## Cost and numerical variation

One RTX 4090 D and one CPU core produced a [common training cache](prefix.json) in 1,769 s across eight blocks (58,485,439,008 bytes and about 420 kJ on the whole board). [Answer training](answers.json) and [prediction training](predict.json) each took about nine further minutes. The [sealed comparison](freeze.json) contains 3,271 calls per arm in the same 460 batches. The independent calculation checked 9,813 records and 372 intervals. Every retained archive reproduced its own feedback, marks and stop on replay.

| Grouped generation | Original | Answer training | Answer and prediction |
|---|---:|---:|---:|
| Processing time, s | 739.1 | 313.6 | 309.9 |
| Decisions | 169,643 | 41,207 | 42,577 |
| Replies reaching the cap | 899 | 15 | 22 |
| Whole-board energy, kJ | 141.1 | 65.5 | 65.9 |
| Peak allocated GPU memory, GiB | 4.76 | 4.79 | 4.79 |
| Identical packets on fresh single calls /52 | 29 | 50 | 48 |

The original wrote far more marks. Grouped time includes output work and cannot be interpreted as an equal-length speedup. The [individual check](single.md) used the same images, token sequences and preprocessed tensors. The original matched the stop in 48 cases. Both updates matched the stop in all 52. Individual results can differ from batched ones, even for greedy decoding. The sample is a reproducibility check without replacement of any original outcome. All source material with access restrictions, actual reply packets and weights stay on the workstation.
