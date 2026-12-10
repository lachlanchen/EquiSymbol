[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# Radial Spaces Learning

用于预测 Python 代码下一个词元的小型语言模型。径向输出层用组和共享槽位表示词元，因果 Transformer 将其预测与前文复制概率及两个训练计数表相结合。

在一张 RTX 4090 D 上训练。在 352,178 个测试位置上，径向模型有 274,117 个可学习参数，困惑度为 28.14；平坦模型有 451,237 个参数，困惑度为 24.91。CPU 重新加载后复现了径向模型的测试结果。

[PDF](../paper/main.pdf) · [API](../references/rerun.md) · [Research protocol](../research/protocol.md) · [Materials](../references/materials.md) · [Conversation](../references/conversation.md) · [GPU](../evidence/gpu.json) · [CPU](../evidence/cpu-replay.json) · [Citation](../CITATION.cff)

请在克隆的仓库中执行下列命令。服务在启动时加载一次权重。生成的 Python 代码可能有语法错误。

```sh
python -m pip install -r requirements.txt
python -m radial.runtime 'from collections import ' --seed 341
python -m uvicorn radial.api:app --host 127.0.0.1 --port 8178
```

[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/lachlanchen)
[![LazyingArt Support](https://img.shields.io/badge/LazyingArt-Support-0EA5E9?style=for-the-badge)](https://chat.lazying.art/donate)
[![PayPal Support](https://img.shields.io/badge/PayPal-Support-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/RongzhouChen)
[![Stripe Support](https://img.shields.io/badge/Stripe-Support-635BFF?style=for-the-badge&logo=stripe&logoColor=white)](https://buy.stripe.com/aFadR8gIaflgfQV6T4fw400)
