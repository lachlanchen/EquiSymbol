[English](README.md) · [العربية](i18n/README.ar.md) · [Español](i18n/README.es.md) · [Français](i18n/README.fr.md) · [日本語](i18n/README.ja.md) · [한국어](i18n/README.ko.md) · [Tiếng Việt](i18n/README.vi.md) · [中文 (简体)](i18n/README.zh-Hans.md) · [中文（繁體）](i18n/README.zh-Hant.md) · [Deutsch](i18n/README.de.md) · [Русский](i18n/README.ru.md)

[![LazyingArt](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# Radial Spaces Learning

This project separates an equidistant symbol code from the probabilities that language learning assigns to those symbols. It includes a small next-token model trained from scratch and a passage reader built on frozen Qwen3-0.6B.

At 32,768 vocabulary pieces and a 12-second training budget on one RTX 4090 D, the compact model achieved **302.25 perplexity against 352.43** for tied flat on 128 external articles. Trainable parameters fell from 3.43M to 1.45M. At 1,000 updates its perplexity was 0.6% higher, inside the prespecified 1% margin. At 8,192 pieces it lost under both budgets. The underlying public results include three seeds, earlier failed models and comparison to adaptive softmax.

The trained 6,150-parameter passage adapter can also operate with bounded group shifts. It scored 54.74 versus 55.09 token F1 on new SQuAD questions and 52.63 versus 53.30 on English TyDi. Both exact match and F1 passed the three-point noninferiority margin on both panels. It changed seven of 256 answers. The backbone supplies the underlying language ability.

[Experimental paper](paper/radial-results.pdf) · [Mathematical proofs](paper/radial-proofs.pdf) · [中文结果](references/radial-results.zh.md) · [Reproduction and API](references/rerun.md) · [Earlier experiments](paper/main.pdf) · [Source materials](references/materials.md) · [Shared chat index](references/conversation.md) · [Citation](CITATION.cff)

~~~sh
python -m pip install -r requirements.txt
python -m radial.runtime 'The expedition reached' --model models/wiki32768-lexical-time --seed 341
python -m pip install -r research/reading-requirements.txt
python -m research.chat_assets
python -m radial.bounded --passage 'Mina received badge KT-72. Leo received badge MB-19.' --question 'Which badge did Leo receive?'
~~~

Run one worker for local Python suggestions with `RADIAL_MODEL=models/python-lexical python -m uvicorn radial.api:app --host 127.0.0.1 --port 8178`. The scratch models generate text and may emit invalid Python. [Verified CPU and HTTP outputs](evidence/deployment-parity.json) · [Frozen chat weights and license](https://huggingface.co/Qwen/Qwen3-0.6B)

[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/lachlanchen)
[![LazyingArt Support](https://img.shields.io/badge/LazyingArt-Support-0EA5E9?style=for-the-badge)](https://chat.lazying.art/donate)
[![PayPal Support](https://img.shields.io/badge/PayPal-Support-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/RongzhouChen)
[![Stripe Support](https://img.shields.io/badge/Stripe-Support-635BFF?style=for-the-badge&logo=stripe&logoColor=white)](https://buy.stripe.com/aFadR8gIaflgfQV6T4fw400)
