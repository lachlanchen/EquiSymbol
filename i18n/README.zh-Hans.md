[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

**[直接打字提问](../evidence/stream-v1/visual-input/room/)** · [读图](../evidence/stream-v1/visual-input/room/predict/camera.png) · [把答案当作下一页](../evidence/stream-v1/visual-input/room/predict/answer-as-source.png) · [“水”的字源解释有误](../evidence/stream-v1/visual-input/room/predict/origin.png)

打开本地阅读器后，可以直接打字，也可以读入字形流或图片。回复是一串能保存、能再读的字形。以 Qwen3-VL-2B-Instruct 为主干的模型把末班车的时间译成了中文，再从自己写出的字形中读出了七点。单凭记忆解释“水”字的演变时，它编造了细节。

[![直接用英语提问，模型给出中文的字形流](../evidence/stream-v1/visual-input/room/predict/typed.png)](../evidence/stream-v1/visual-input/room/)

## 从整页到字形流

**[试读中文](https://lachlan.lazying.art/EquiSymbol/book.html) · [查看竖排古籍的自动切分](https://lachlan.lazying.art/EquiSymbol/book.html?sample=leaf) · [英文问答](https://lachlan.lazying.art/EquiSymbol/book.html?lang=en)** · [实测结果与离线包说明](../evidence/stream-v1/page-encoder/scroll/book/)

粘贴一张书页，或者直接打字。模型会把图像切成字形，按阅读顺序排列。点选其中一格可以看原图、修改笔画，再看答案变不变。答案是一段从页面选出的原始字形，不认识的字也能保留。模型目前会漏字，比如把“小周”截成“小”。古籍页面用于检查切分，尚未验证释读能力。

## 没有编码，也能读回原图

[打开中文问答](http://127.0.0.1:8180/read?example=river&pointer=glyphs) · [英文问答](http://127.0.0.1:8180/read?example=solar&pointer=glyphs) · [含未编码字形的页面](http://127.0.0.1:8180/read?example=ink) · [命令行和实测结果](../evidence/stream-v1/open-print/interface/)

交互链接使用本机服务。可以直接输入一段话、粘贴图片，或者把模型上一次回答的字形流重新读入。点选某个字，可以核对原图，也可以修改它的视觉向量。图中“东海”两个字来自原文，模型选出了它们的位置。[完整语言评分](../evidence/stream-v1/open-print/interface/river-complete.png)在同一题里多截了前文。这两道题展示了用法。[更大规模的评测](../evidence/stream-v1/visual-selection/attention/)保留了所有题目和失败结果。

[![中文问答返回原文中“东海”两个字形](../evidence/stream-v1/open-print/interface/river-glyphs.png)](../evidence/stream-v1/open-print/interface/)

[图文检测模型](../evidence/stream-v1/open-print/)在新选的重排段落中完整保留了 150 个字图中的 134 个。漏检的 16 个中，15 个紧挨另一个字图。只靠低置信度筛选，101 段纯文本都会误报。两种读法都保留了第一层的原始裁图。

## 一张书页，两种读法

[在已启动的工作台上打开中英双语样页](http://127.0.0.1:8180/read?example=paper)，也可以[用 CPU 读取自己的图片](../models/glyph-stream/flow/)。点击正文里的一个字，能看到对应的原始笔画。字形流、模型的读法和两者之间的位置对应表都可以下载。在 [578 张清晰和受损的页面图片](../evidence/stream-v1/flow/)中，一个有 7,811 个参数的模型学会了在换行处接续单词、加空格或分段。全文读对的图片从 9 张增加到 281 张。读完受损页面后，自训的 7,952 万参数语言模型答对了 91/192 道英文题和 34/152 道中文题。

[![在原图和读出的段落里同时选中一个字](../evidence/stream-v1/flow/browser/page-view.png)](../evidence/stream-v1/flow/)

## 给没有编码的字形留个位置

[打开字形流工作台的使用说明](../evidence/stream-v1/reading-layer/use.md)。打字和图片都能送入同一条字形流，图像会自动切分。读不出的字可以保留原图。生成时可以先看编码前的图，再看模型的文字读法。输入「日月山水」，把「月」的视觉向量复制到第一个位置，模型会读出「月月山水」。原图仍是「日月山水」。

[![在浏览器里查看每个字的笔画、四个坐标和 384 维视觉向量](../evidence/stream-v1/reading-layer/browser/reading.png)](../evidence/stream-v1/reading-layer/use.md)

[四张小表](../evidence/stream-v1/reading-layer/)把识字输出层从 672 万个参数降到 14.9 万。计入自训语言主干、视觉编码器和固定参照表，这条路径的数值总量下降 7.08%。[阅读测试](../evidence/stream-v1/reading-layer/transfer/)中，预先分好的字形和键入的英文都答对 92/192 题，中文分别为 31/152 和 33/152。连续排版的带噪英文页上，新层只答对 13 题，原有读法答对 68 题。

## 早期从零训练的视觉语言模型

同一个 2,105 万参数模型在浏览器中读取文字和图片，逐步生成答案与字形。单张 RTX 4090 D 完成了累计 265,386 次更新。换用未参加训练的文章后，英文精确回答从 5/64 升到 14/64，中文从 4/64 升到 7/64。中文提升的区间仍包含零，32 篇中文材料中有 27 篇来自司法阅读语料。把文章换成无关文章后，两种语言均为 0/64。 [在线试用](https://lachlan.lazying.art/EquiSymbol/chat/) · [原始结果](../evidence/native-grounded-v1/reading/result.json)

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
