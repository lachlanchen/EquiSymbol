# EquiSymbol on 2.72 million English stories

Three scratch models each received 536,870,912 next-token targets on one RTX 4090 D. The full corpus contains 555,785,355 tokens. Each arm traversed the same permutation of nonoverlapping input blocks and used 96.6% of the available token count. The public checkpoint uses the common-exit radial head. [Live story playground](https://lachlan.lazying.art/EquiSymbol/) · [Study PDF](../paper/equisymbol-stories.pdf) · [Model card](../docs/model/README.md)

## Held-out prediction

All models scored the original bytes of the same 512 new publisher-validation stories and 60 Wikipedia prefixes. The unit is bits per UTF-8 byte under the respective canonical tokenizers. Lower is better.

| Model | Total parameters | English stories | WikiText-2 | 95% interval, radial minus model on stories |
|---|---:|---:|---:|---|
| EquiSymbol | 10,543,072 | 0.4469 | 3.6338 | — |
| Tied flat, same blocks | 12,715,776 | 0.4434 | 3.7699 | +0.0017 to +0.0054 |
| Tied flat, matched size | 10,550,272 | 0.4591 | 3.7392 | -0.0141 to -0.0103 |
| Qwen3-0.6B | 596,049,920 | 0.7630 | 1.1565 | -0.3271 to -0.3049 |
| Qwen3-0.6B-Base | 596,049,920 | 0.6372 | 0.9545 | -0.2012 to -0.1794 |
| Published TinyStories-8M | 19,702,528 | 0.5017 | 3.3662 | -0.0611 to -0.0486 |

At matched total size, EquiSymbol saved 0.0122 bits/byte on the reserved stories. At the same block capacity the larger flat head saved 0.0035 bits/byte. Both comparisons met the specified practical margin.

The matched-size flat model uses 416-wide MLPs in place of the 768-wide MLPs in the other two scratch models. Moving capacity into the blocks changes the comparison at fixed total size. The first flat control keeps block capacity fixed and spends additional parameters on its embedding. Both controls used the same producer seed and schedule. The interval is a paired 10,000-draw document bootstrap at a single training seed. The prespecified practical margin was +0.05 bits/byte. [Primary protocol](../research/extended/protocol.md) · [Matched-size protocol](../research/extended/capacity-protocol.md) · [Source scores](../evidence/extended/test.json) · [External controls](../evidence/extended/external.json)

## Compute and generation

Optimizer steps took 22.10 device-minutes for EquiSymbol, 16.92 for the same-block flat head and 16.16 for the matched-size control. The first two ran in alternation. Their fit took 39.84 elapsed minutes. The size-matched fit took 16.62 elapsed minutes. The shared training process peaked at 1.78 GiB of CUDA allocations. Data preparation, external evaluation and browser delivery have separate costs. [Paired fit](../evidence/extended/fit.json) · [Matched-size fit](../evidence/extended/capacity-fit.json)

The browser loads 21.10 MB of weights. Two live runs of the same opening with seed 23 produced identical text. Generation also reproduced after cancelling and restarting. The measured wall times were 3.27 and 2.52 seconds on the project workstation; network and device speed affect these values. [Live browser receipt](../evidence/extended/playground.json) · [All fixed samples](../docs/comparison.json)

[![The live story desk after generation](../evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

## Following a supplied fact

The 48 authored counterfactual pairs change color, recipient, destination or negation. Both members must be correct for pair credit. Free scoring takes the first word of greedy continuation. Supplied scoring compares the probabilities of complete alternatives. Twelve substitutions share each construction.

| Model | Both supplied / 48 | Both free / 48 | First word / 96 |
|---|---:|---:|---:|
| EquiSymbol | 20 | 13 | 38 |
| Tied flat, same blocks | 13 | 10 | 28 |
| Tied flat, matched size | 12 | 7 | 26 |
| Qwen3-0.6B | 35 | 30 | 73 |
| Qwen3-0.6B-Base | 39 | 33 | 76 |
| Published TinyStories-8M | 25 | 14 | 40 |

[All prompts and individual scores](../evidence/extended/external.json) · [Question construction](../research/extended/probes.py)

## What equal symbol identities preserve

At neutral scores the 1,024 direct exits each have weight one, and the 224 groups of 32 each have weight 32. Inside a group each slot has probability 1/32. Every neutral symbol therefore receives 1/8,192. With trained weights a context can strongly favor one word. A transported permutation of all token IDs reproduced every log probability exactly across the first 16 held prefixes. [Derivation](equal-symbols.md) · [Four kernel-checked statements](../evidence/extended/lean.json) · [Matched loss decomposition](../evidence/extended/factors.json)

The V2 corpus is synthetic. A literal overlap scan found zero full test stories in the training stream. Every held story had a longest shared span shorter than a quarter of its length. Shared plots, paraphrases and pretraining exposure of external models remain possible. A few sampled stories and four controlled prompt patterns do not measure open-ended conversation or human literary preference. [Corpus scan with per-story training witnesses](../evidence/extended/overlap.json) · [Generated continuations](../evidence/extended/sample-overlap.json) · [TinyStories](https://arxiv.org/abs/2305.07759)

Both published Qwen checkpoints are evaluated as raw language models. The optional Chinese conversation page uses the distinct post-trained Qwen3-0.6B checkpoint and a chat template. [Local conversation](https://lachlan.lazying.art/EquiSymbol/chat/) · [Chinese two-turn smoke test](../evidence/extended/local-chat.json) · [Earlier 67.1M-token study and training commands](stories.md)

## Restore a checkpoint

The radial checkpoint ships with the repository and powers the public page. The release also distributes the conventional same-block and matched-size checkpoints with their original codecs. Each archive contains a restore manifest and SHA-256 digests. [Model downloads](https://github.com/lachlanchen/EquiSymbol/releases/tag/equisymbol-story-v1) · [Download checksums](../evidence/extended/downloads.json)

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "In the attic, Sam found a blue door." --seed 23
gh release download equisymbol-story-v1 --repo lachlanchen/EquiSymbol --pattern equisymbol-story-capacity.tar.gz
tar -xzf equisymbol-story-capacity.tar.gz
python -m radial.story_runtime "In the attic, Sam found a blue door." --model capacity --seed 23
```
