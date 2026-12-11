[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## 視覚言語モデル

EquiSymbol Native は、RTX 4090 D 1枚でゼロから学習した約2,105万パラメータのモデルです。ブラウザー上で文章と画像を読み取ります。新しい記事による評価では、完全一致の回答が英語で64問中5問から14問、中国語で64問中4問から7問になりました。中国語の改善幅の信頼区間にはゼロが含まれます。 [チャットを開く](https://lachlan.lazying.art/EquiSymbol/chat/) · [評価結果](../evidence/native-grounded-v1/reading/result.json)

## GPU 1枚で学習する中英対話モデル

EquiSymbol は語の断片の字形を読み、次のトークンを選ぶ前にその画素を予測します。ローカルの対話画面でテキストや画像を入力し、実際に生成されたトークンの確率を確認できます。 [対話と学習](../references/vision-chat.md) · [データと参考資料](../references/training-materials.md)

[EquiSymbol Micro · 1.03M](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [MiniMind · 6.14M](../models/minimind-factored/README.md) · [PDF](../paper/tenfold.pdf)

## 物語を書く

英語で最初の一文を入力してください。ブラウザーが学習済みの重みを読み込み、手元の端末で続きを生成します。図には記号グループの予測確率が現れます。乱数の種を変えると別の結末を読めます。

**[物語の作業台を開く](https://lachlan.lazying.art/EquiSymbol/)** · [結果・計算費用・限界](../references/full-stories.md)

[![モデルを開く](../evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

**GPU 1枚での評価** · bits / UTF-8 byte ↓

| モデル | 英語の物語 (512) | Wikipedia (60) |
|---|---:|---:|
| EquiSymbol | 0.447 | 3.634 |
| Softmax・同じブロック | 0.443 | 3.770 |
| Softmax・同程度のパラメータ数 | 0.459 | 3.739 |
| Qwen3-0.6B | 0.763 | 1.157 |

[研究報告](../references/full-stories.md) · [PDF](../paper/equisymbol-stories.pdf)

## モデルの仕組み

EquiSymbol は有限のアルファベットの各記号に等距離の識別符号を与え、中立状態では一様な分布をとります。因果 Transformer が文脈に応じた次の語の確率を学習します。小型の出力層がグループとその中の記号を選び、通常の平坦な softmax との比較には同じ GPU と訓練例を使います。

## 実験

英語の物語を対象に、独自の径方向モデル、通常の出力層、公開モデル Qwen3-0.6B の予測を同一の UTF-8 本文で評価しました。先行する Wikipedia と Python の実験は三つの乱数種を使用しています。読解用アダプターは固定した Qwen を利用します。

[TinyStories](../evidence/extended/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

## CPU で実行

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23
```

## 理論と資料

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
