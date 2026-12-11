[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## 從零訓練的 EquiSymbol Native

這個中英文視覺語言模型有 2,105 萬個參數，權重來自一張 RTX 4090 D 上的 250,344 次參數更新。聊天頁直接在瀏覽器運行模型，可輸入文字或上傳圖片。在新的 128 對中英測試句上，兩個資料集、兩個翻譯方向的字元 F2 均有提升。在中英文各 64 道文章題上，發布模型分別答對 12 道和 0 道。在 16 張完整字書頁面上，它仍未給出一次完全正確的字源解釋。[開啟自訓模型](https://lachlan.lazying.art/EquiSymbol/chat/) · [瀏覽器實測回答](../evidence/native-balanced-v1/public-reading/result.json) · [完整測量](../evidence/native-balanced-v1/selection.json)

## 單卡中英文視覺語言模型

EquiSymbol 用一張顯示卡調整同一個中英文模型。模型讀取輸入詞元的字形，並在選擇下一個詞元前預測像素。聊天頁支援自由提問和上傳圖片，也可查看實際輸出詞元的分組機率。 [聊天與訓練](../references/vision-chat.md) · [資料與參考文獻](../references/training-materials.md)

[EquiSymbol Micro · 1.03M](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [MiniMind · 6.14M](../models/minimind-factored/README.md) · [PDF](../paper/tenfold.pdf) · [中英文完整实验结果](../references/tenfold.zh.md)

## 寫一個故事

輸入一句英文開頭。瀏覽器下載實際權重，在你的裝置上逐詞續寫，並顯示每組符號的機率。更換種子就能讀到另一個結局。

**[開啟故事工作臺](https://lachlan.lazying.art/EquiSymbol/)** · [結果、成本與限制](../references/full-stories.md)

[![開啟訓練後的模型](../evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

**單卡實測** · bits / UTF-8 byte ↓

| 模型 | 英文故事 (512) | 百科片段 (60) |
|---|---:|---:|
| EquiSymbol | 0.447 | 3.634 |
| 傳統 softmax，相同主幹 | 0.443 | 3.770 |
| 傳統 softmax，相近參數量 | 0.459 | 3.739 |
| Qwen3-0.6B | 0.763 | 1.157 |

[完整研究](../references/full-stories.md) · [PDF](../paper/equisymbol-stories.pdf)

## 模型原理

EquiSymbol（等距符號）為有限字母表中的符號提供等距身分編碼，中性狀態給每個符號相同機率。因果 Transformer 從上下文學習不同詞語的機率。緊湊輸出層先選組再選組內符號，傳統對照使用相同訓練樣本和顯示卡。

## 實驗

單卡故事實驗比較本專案的徑向模型、以相同資料訓練的傳統模型及開源 Qwen3-0.6B。三者均依據相同的 UTF-8 原文評分。先前的百科及 Python 實驗使用三個隨機種子。另一個閱讀適配器使用凍結的千問模型。

[TinyStories](../evidence/extended/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

## 在本機 CPU 執行

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23
```

## 數學與研究材料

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
