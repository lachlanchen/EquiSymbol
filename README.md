[English](README.md) · [العربية](i18n/README.ar.md) · [Español](i18n/README.es.md) · [Français](i18n/README.fr.md) · [日本語](i18n/README.ja.md) · [한국어](i18n/README.ko.md) · [Tiếng Việt](i18n/README.vi.md) · [中文 (简体)](i18n/README.zh-Hans.md) · [中文（繁體）](i18n/README.zh-Hant.md) · [Deutsch](i18n/README.de.md) · [Русский](i18n/README.ru.md)

[![LazyingArt](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# Radial Spaces Learning

A small language model for Python next-token suggestions. The radial head represents a token by a group and a shared slot. A causal Transformer combines that distribution with prefix copying and two training-count tables.

The release used one RTX 4090 D. On 352,178 held-out positions, the radial model reached 28.14 perplexity with 274,117 learned parameters. The matched flat model reached 24.91 with 451,237 parameters. A fresh CPU restore reproduced the radial test score.

[Research paper (PDF)](paper/main.pdf) · [LaTeX](paper/main.tex) · [API](references/rerun.md) · [Research protocol](research/protocol.md) · [Materials](references/materials.md) · [Conversation](references/conversation.md) · [GPU](evidence/gpu.json) · [CPU](evidence/cpu-replay.json) · [Citation](CITATION.cff)

Across 72 controlled GPU fits, the trade-off was clearest at 32,768 vocabulary pieces on WikiText-2. Radial used 89% fewer learned parameters than tied flat and trained at 305k versus 147k target tokens/s. At equal time it cost 0.0215 additional bits per byte. Frequency-ranked adaptive softmax reached 1.759 bits/byte against 1.833 for radial. On 73 held-out Python line completions, radial recovered zero exact lines and three replacements compiled. [Study data](evidence/study.json) · [Implementation controls](evidence/implementation-summary.json) · [Line-completion results](evidence/completion.json)

Run from the cloned repository. The API loads the bundled weights once. Sampled text can be invalid Python.

```sh
python -m pip install -r requirements.txt
python -m radial.runtime 'from collections import ' --seed 341
python -m uvicorn radial.api:app --host 127.0.0.1 --port 8178
```

[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/lachlanchen)
[![LazyingArt Support](https://img.shields.io/badge/LazyingArt-Support-0EA5E9?style=for-the-badge)](https://chat.lazying.art/donate)
[![PayPal Support](https://img.shields.io/badge/PayPal-Support-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/RongzhouChen)
[![Stripe Support](https://img.shields.io/badge/Stripe-Support-635BFF?style=for-the-badge&logo=stripe&logoColor=white)](https://buy.stripe.com/aFadR8gIaflgfQV6T4fw400)
