[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## 寫一個故事

輸入一句英文開頭。瀏覽器下載實際權重，在你的裝置上逐詞續寫，並顯示每組符號的機率。更換種子就能讀到另一個結局。

**[開啟故事工作臺](https://lachlan.lazying.art/EquiSymbol/)** · [結果、成本與限制](../references/stories.md)

## 模型原理

EquiSymbol（等距符號）為有限字母表中的符號提供等距身分編碼，中性狀態給每個符號相同機率。因果 Transformer 從上下文學習不同詞語的機率。緊湊輸出層先選組再選組內符號，傳統對照使用相同訓練樣本和顯示卡。

## 實驗

單卡故事實驗比較本專案的徑向模型、以相同資料訓練的傳統模型及開源 Qwen3-0.6B。三者均依據相同的 UTF-8 原文評分。先前的百科及 Python 實驗使用三個隨機種子。另一個閱讀適配器使用凍結的千問模型。

[TinyStories](../evidence/story/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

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
