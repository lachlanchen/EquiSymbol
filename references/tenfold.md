# Tenfold parameter compression

[Research report](../paper/tenfold.pdf) · [中文](tenfold.zh.md) · [Live story model](https://lachlan.lazying.art/EquiSymbol/?model=micro)

EquiSymbol Micro stores **1,030,752** learned scalars, compared with **10,543,072** in the original model (10.23×). On 512 new stories it used 0.6443 bits per UTF-8 byte, compared with 0.4619 for the reference. The registered joint near-parity test **failed**. The standalone checkpoint was selected by development loss (extra distillation).

| Model | Parameters | Story bits/byte ↓ | Wiki bits/byte ↓ | Both forced choices | Both free answers |
|---|---:|---:|---:|---:|---:|
| reference | 10,543,072 | 0.4619 | 3.777 | 3/48 | 0/48 |
| same original blocks, flat | 12,715,776 | 0.4605 | 3.862 | 2/48 | 0/48 |
| matched original size, flat | 10,550,272 | 0.4755 | 3.848 | 14/48 | 9/48 |
| MiniMind-3 full-SFT | 63,912,192 | 1.3336 | 1.921 | 11/48 | 0/48 |
| scratch, seed 1 | 1,030,752 | 0.6509 | 4.252 | 2/48 | 2/48 |
| scratch, seed 2 | 1,030,752 | 0.6520 | 4.195 | 6/48 | 2/48 |
| scratch, seed 3 | 1,030,752 | 0.6481 | 4.177 | 0/48 | 0/48 |
| factorized flat | 1,032,448 | 0.6794 | 4.417 | 0/48 | 0/48 |
| extra hard labels | 1,030,752 | 0.6466 | 4.231 | 1/48 | 1/48 |
| extra distillation | 1,030,752 | 0.6443 | 4.173 | 1/48 | 0/48 |

Selected minus reference, paired 95% intervals: story bits/byte +0.1824 [+0.1776, +0.1870], WikiText-2 bits/byte +0.3964 [+0.3246, +0.4856], and both-correct free answers +0.0000 [+0.0000, +0.0000] (fraction of pairs). The strict limits were +0.010 bits/byte and −0.05 on free answers. Using the older +0.050 story allowance gives a failure on story loss alone.

The first 536,870,912-target fit took 13.41 minutes. The corpus contained 2,717,494 distinct synthetic English stories. The deployed fit used 134,217,728 targets in its last training stage. Each extra stage starts from the first scratch checkpoint. On one CPU thread Micro decoded 245.5 tokens/s and the reference 60.1 tokens/s for the same fixed-work benchmark.

An exact substring audit found 0/512 complete test token sequences in the full training stream. In 512 cases the longest matching span covered less than half the test story. Synthetic test text can still share topics, constructions and shorter passages with training.

## Bilingual dialogue

MiniMind-3 is a separate compression control. It uses 8 distinct layers and low-rank factors, initialized from the public teacher and recovered with hard targets plus distillation. Only factors, normalization weights and the tokenizer are needed at inference.

| Language | Checkpoint | Bits/byte ↓ | Loss difference from teacher [95% CI] | Both exact answers |
|---|---|---:|---|---:|
| zh | teacher | 0.5898 | +0.0000 [+0.0000, +0.0000] | 0/32 |
| zh | initial | 4.4162 | +3.8264 [+3.5787, +4.0933] | 0/32 |
| zh | final | 1.3490 | +0.7592 [+0.7007, +0.8219] | 0/32 |
| en | teacher | 0.4982 | +0.0000 [+0.0000, +0.0000] | 0/32 |
| en | initial | 5.1326 | +4.6343 [+4.4110, +4.8712] | 0/32 |
| en | final | 1.2553 | +0.7571 [+0.7027, +0.8141] | 0/32 |

Compression changes 63,912,192 learned scalars to 6,142,208 (10.41×). The recovered model's three-part gate failed in Chinese and failed in English. Each language has 64 held publisher answers and 32 paired authored questions. The four prompt constructions underrepresent ordinary conversation. Public data may have been seen by the teacher.

## External reading

Belebele supplies 128 parallel passages and questions per language. Each of four answer rotations is scored from the model's first-letter distribution among A–D. A fixed letter yields exactly 25%. Free generation is also archived.

| Model | English rotation accuracy | Chinese rotation accuracy | English / Chinese cases correct on all four rotations |
|---|---:|---:|---:|
| reference | 26.0% | 25.0% | 0/128 · 0/128 |
| micro | 24.4% | 25.0% | 0/128 · 0/128 |
| teacher | 25.0% | 24.8% | 0/128 · 0/128 |
| initial | 25.2% | 24.8% | 0/128 · 0/128 |
| final | 25.2% | 24.6% | 0/128 · 0/128 |

Story models cropped 115/128 English and 128/128 Chinese cases to their 256-token context. The MiniMind model family used complete prompts. The external test was supplementary and never used for selecting a checkpoint. [Belebele dataset and paper](https://huggingface.co/datasets/facebook/belebele)

## Reproduce

Install the dependencies in `research/story-requirements.txt`. Run the CPU CLI in the repository root.

```sh
python -m radial.story_runtime "The fox opened the box." --model docs/micro/model
python -m radial.factored_minimind "请用一句话描述秋天。" --model models/minimind-factored
```

[Story registration](../research/tenfold/protocol.md) · [Dialogue registration](../research/tenfold/minimind-protocol.md) · [External reading registration](../research/tenfold/belebele-protocol.md) · [All checkpoint hashes](../evidence/tenfold/downloads.json) · [Training data and restrictions](../evidence/tenfold-dialogue/data.json) · [Original MiniMind](https://github.com/jingyaogong/minimind)

Cross-layer weight sharing, factorized embeddings, adaptive output layers and teacher distillation have published precedents. The evidence here is a controlled single-GPU test at two fixed parameter budgets. Model quality outside the measured domains and acceptance by a publication venue remain open.

## Reading short English records

Both checkpoints received the same 8,192 training batches. Swapping two values changes the answer to an otherwise identical question. A pair earns credit when the model freely generates the correct word and stops on both versions. Each task and layout has 128 pairs drawn from families of names and objects held out from adaptation.

| Wording | Task | 1.03M | 10.54M |
|---|---|---:|---:|
| familiar | color | 128/128 | 128/128 |
| familiar | location | 128/128 | 128/128 |
| familiar | recipient | 128/128 | 128/128 |
| unseen | color | 128/128 | 128/128 |
| unseen | location | 128/128 | 128/128 |
| unseen | recipient | 109/128 | 128/128 |

For familiar wording the small and large readers scored 384/384 and 384/384. The family-paired 95% interval for the difference was [+0.00, +0.00] percentage points. The registered endpoint passed.

For unseen wording the small and large readers scored 365/384 and 384/384. The family-paired 95% interval for the difference was [-7.03, -2.86] percentage points. The registered endpoint failed.

On a further 256 held stories the small model changed from 0.6544 to 0.7005 bits/byte after adaptation. The large model changed from 0.4736 to 0.5103. This comparison covers deliberately constructed two-object records. Both original models scored zero on the earlier 48-pair free test, so matching those scores supplies no positive evidence of competence.

[Try the record reader](https://lachlan.lazying.art/EquiSymbol/records/) · [All pairs, outputs and model hashes](../evidence/tenfold-ledger/) · [Prospective protocol](../research/tenfold/ledger-protocol.md)
