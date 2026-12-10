# Radial passage reader

Given a passage and a question, this model generates a short answer. The learned component has 6,150 parameters on a frozen Qwen3-0.6B backbone (596,049,920 parameters). Passage occurrence, matching suffixes of the generated answer and the end token define groups. The readout can change their masses while retaining pretrained odds inside a group. The training objective is exactly the token objective up to a fixed within-group loss.

The checkpoint was fitted on 1,024 SQuAD 1.1 training questions, with distinct paragraphs and 5,629 supervised positions including stops. A single RTX 4090 D took 30.42 seconds to collect shared features and 0.64 seconds to optimize the radial head. Peak allocated GPU memory for the complete three-arm training process was 8.12 GiB. The same-size fixed-partition and 152,960-parameter rank-one softmax controls are distributed for reproduction. All three training passes used the same examples and minibatch order. The standalone adapter requires the pinned base checkpoint.

Run from the repository root. The asset command downloads the original SQuAD data and the pinned 1.50 GB base checkpoint. The runtime defaults to CPU. On a dedicated GPU expose one device and add `--device cuda`.

```sh
python -m pip install -r research/reading-requirements.txt
python -m research.chat_assets
python -m radial.reading --passage 'Mina received badge KT-72. Leo received badge MB-19.' --question 'Which badge did Mina receive?'
python -m radial.reading --passage '茶叶放在蓝盒里，咖啡放在红盒里。' --question '咖啡放在哪里？'
```

For unrestricted conversation, `python -m radial.chat '用中文解释什么是蒸发。'` uses the same pretrained language model with an exact hierarchical readout. This route inherits its language ability from Qwen. The passage-specific parameters are used by the first two commands. For a neutral finite identity sampler use `radial.identity.Alphabet(N).sample()`. A trained language prompt generally has a nonuniform token distribution.

The base is released by the Qwen team under Apache 2.0. SQuAD is distributed by its authors under CC BY-SA 4.0. The test is on a subset of publicly available development questions, which may have been seen during pretraining. Model outputs can be incorrect. [Qwen model card](https://huggingface.co/Qwen/Qwen3-0.6B) · [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) · [Training receipt](fit.json) · [Study design](../../research/reading-protocol.md)

The bounded two-demonstration route uses these same trained weights and permits the full vocabulary. Start it with `python -m radial.bounded --passage PASSAGE --question QUESTION`. On 256 new SQuAD and English TyDi paragraphs seven outputs changed from the flat baseline. Exact match and F1 remained within a preregistered three-point noninferiority margin on each panel. [Original outputs and intervals](../../evidence/bounded/) · [Matched constrained decoder](../../evidence/constrained/) · [CPU serving checks](../../evidence/deployment-parity.json)
