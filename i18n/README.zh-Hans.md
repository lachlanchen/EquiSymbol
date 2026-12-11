[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## 从零训练的视觉语言模型

EquiSymbol Native 的 2,105 万个神经网络参数全部从随机初始化开始训练。文字和图片进入同一个解码器，模型逐步预测下一个符号和它的墨迹。训练语料包括 3.39 亿个中英文预训练词元，也包括图文问答、翻译和字书条目。工作站聊天页展示真实输出和检查点步数。[模型说明与运行方法](../models/native-glyph/README.md) · [直接在浏览器中运行自训权重](https://lachlan.lazying.art/EquiSymbol/chat/) · [Python 笔记本](https://colab.research.google.com/github/lachlanchen/EquiSymbol/blob/main/notebooks/EquiSymbol_Native.ipynb)

公开权重来自一张 RTX 4090 D 上的 250,344 次参数更新。新的 128 对中英测试句在 OPUS-100 和 FLORES-101 两个数据集、两个翻译方向上的字符 F2 均有提升。给模型一篇关于零食物语的文章，问创办年份，它答对了“1997年”；换掉文章，它答“18世纪”。问零食来自哪个国家，它给了几个城市名，原文答案是日本。发布模型在中英文各 64 道文章题上分别答对 12 道和 0 道，在 16 张未参加这项训练的完整字书页面上也没有给出一次完全正确的字源解释。[浏览器实测回答](../evidence/native-balanced-v1/public-reading/result.json) · [全部测量](../evidence/native-balanced-v1/selection.json)

[![浏览器自训模型阅读零食物语原文并回答创办年份](../evidence/native-balanced-v1/public-reading/zh-gain.png)](https://lachlan.lazying.art/EquiSymbol/chat/)

## 历史字形模型与预训练骨干对照实验

**[打开字形研读室，直接体验](https://lachlan.lazying.art/EquiSymbol/glyphs/)** · [在自己的 Colab 上用文字或图片对话](https://colab.research.google.com/github/lachlanchen/EquiSymbol/blob/main/notebooks/EquiSymbol_Native.ipynb)

输入一个汉字，或上传一张现代字形图片。浏览器里的 87.8 万参数模型会画出六类古文字预测；下方有对应的馆藏实例，可以逐栏核对。在训练未见的 128 个字族上，它与真实笔画的平均交并比为 0.260，239 万参数版本为 0.261。[模型、数学与实测限制](../references/historical-glyph.md) · [从「清」追到声符和意符](https://lachlan.lazying.art/EquiSymbol/glyphs/?char=清)

在另一个字书阅读任务上，模型用 803 张资料页继续训练。在 24 个留出字中，同时给全《说文》原文和至少一个英文释义的从 0 个增到 9 个。下面是真实对话截图；它把「雀」译作 *sparrow*，也会把「絡」释文里的「漚」错读成「渥」。公开浏览器运行字形模型，完整问答在自己的计算环境中运行。[配对评测与原始回答](../references/historical-glyph.md#bilingual-dictionary-reading)

[![字形研读室正在读「雀」的原文并生成英文译词](../evidence/multimodal/historical-glyph/bilingual/browser.png)](https://lachlan.lazying.art/EquiSymbol/glyphs/?char=雀)

## 单卡中英文视觉语言模型

EquiSymbol 在一张显卡上适配同一个中英文模型。模型读取输入词元的字形，并在选择下一个词元前预测它的像素。聊天页支持自由提问和上传图片，还能查看实际生成词元的分组概率。 [聊天与训练](../references/vision-chat.md) · [数据和参考资料](../references/training-materials.md)

在 1,536 张页面上训练了 3,072 个自然问题后，模型在另外 64 篇文章上的精确回答从 58/128 提升到 99/128。允许同义表达和完整长句时，首题的完整回答从 56/64 增至 57/64。[训练结果与真实两轮问答](../references/paired-page-reading.md)

在此前的 32 篇中文文章上，同时做到「给对页答对、换错页指出依据不足」的问题从 6 道增加到 13 道。给正确页时，两个版本均有 14 道与参考答案完全匹配。[配对结果和实际聊天记录](../references/grounded-page-training.md)

在预留的 24 个汉字字族上，一位不知道输入条件的模型评审给正确词条图片下的 11 个回答评为完整。换成其他词条，完整回答为 0 个。确定性训练用压缩权重逐位复现了 8 次完整更新，显存峰值从 5.88 GB 降至 5.20 GB，耗时为原来的 1.60 倍。[原书问答及实例](../references/formation-reading.md) · [训练实测](../evidence/multimodal/deterministic-storage/result.json)

[Nature 风格论文](../paper/visual-language/nature.pdf) · [NeurIPS 风格论文](../paper/visual-language/neurips.pdf) · [模型权重与实测结果](../models/vision-chat/README.md)

[EquiSymbol Micro · 1.03M](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [MiniMind · 6.14M](../models/minimind-factored/README.md) · [PDF](../paper/tenfold.pdf) · [中英文完整实验结果](../references/tenfold.zh.md)

## 写一个故事

输入一句英文开头。浏览器下载真实权重，在你的设备上逐词续写，同时显示每组符号的概率。换一个种子，可以读到另一个结局。

**[打开故事工作台](https://lachlan.lazying.art/EquiSymbol/)** · [结果、成本与局限](../references/full-stories.zh.md)

[![打开训练后的模型](../evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

**单卡实测** · bits / UTF-8 byte ↓

| 模型 | 英文故事 (512) | 百科片段 (60) |
|---|---:|---:|
| EquiSymbol | 0.447 | 3.634 |
| 传统 softmax，相同主干 | 0.443 | 3.770 |
| 传统 softmax，相近参数量 | 0.459 | 3.739 |
| Qwen3-0.6B | 0.763 | 1.157 |

[完整研究](../references/full-stories.zh.md) · [PDF](../paper/equisymbol-stories.pdf)

## 模型原理

EquiSymbol（等距符号）给有限字母表中的每个符号一个等距身份编码，中性状态对所有符号赋予相同概率。因果 Transformer 从上下文中学会偏好某些词。紧凑输出层把预测分为选组和组内选择，传统对照用相同的训练样本和显卡。

## 实验

单卡故事实验比较了英文续写的三种方案：自己训练的径向模型、相同数据的传统输出层、开源 Qwen3-0.6B。三者按同一段 UTF-8 文本评分。此前的百科和 Python 实验包含三个随机种子。另一个阅读适配器使用冻结的千问底座。

[TinyStories](../evidence/extended/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

## 在本机 CPU 上运行

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23
```

## 数学与研究材料

[PDF](../paper/radial-proofs.pdf) · [ChatGPT](../references/conversation.md) · [Archives](../references/materials.md) · [API](../references/rerun.md) · [CITATION.cff](../CITATION.cff)

```bibtex
@software{chen_equisymbol,
  author = {Chen, Rongzhou},
  title = {EquiSymbol},
  url = {https://github.com/lachlanchen/EquiSymbol}
}
```

<!-- support:start -->
[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/lachlanchen)
[![LazyingArt Support](https://img.shields.io/badge/LazyingArt-Support-0EA5E9?style=for-the-badge)](https://chat.lazying.art/donate)
[![PayPal Support](https://img.shields.io/badge/PayPal-Support-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/RongzhouChen)
[![Stripe Support](https://img.shields.io/badge/Stripe-Support-635BFF?style=for-the-badge&logo=stripe&logoColor=white)](https://buy.stripe.com/aFadR8gIaflgfQV6T4fw400)
<!-- support:end -->
