[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# Radial Spaces Learning

نموذج لغوي صغير لاقتراح الرمز التالي في شيفرة بايثون. يمثّل الرأس الشعاعي الرمز بمجموعة وخانة مشتركة، ويجمع المحوّل السببي تنبؤه مع النسخ من السياق وجدولين للتكرارات.

دُرّب النموذج على بطاقة RTX 4090 D واحدة. في 352,178 موضع اختبار بلغ الارتباك 28.14 للنموذج الشعاعي ذي 274,117 معاملاً و24.91 للنموذج المسطح ذي 451,237 معاملاً. أعاد التشغيل على المعالج المركزي إنتاج النتيجة.

[PDF](../paper/main.pdf) · [API](../references/rerun.md) · [Research protocol](../research/protocol.md) · [Materials](../references/materials.md) · [Conversation](../references/conversation.md) · [GPU](../evidence/gpu.json) · [CPU](../evidence/cpu-replay.json) · [Citation](../CITATION.cff)

نفّذ الأوامر من المستودع المستنسخ. تحمّل الخدمة الأوزان مرة واحدة. قد تكون الشيفرة المولّدة غير صالحة.

```sh
python -m pip install -r requirements.txt
python -m radial.runtime 'from collections import ' --seed 341
python -m uvicorn radial.api:app --host 127.0.0.1 --port 8178
```

[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/lachlanchen)
[![LazyingArt Support](https://img.shields.io/badge/LazyingArt-Support-0EA5E9?style=for-the-badge)](https://chat.lazying.art/donate)
[![PayPal Support](https://img.shields.io/badge/PayPal-Support-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/RongzhouChen)
[![Stripe Support](https://img.shields.io/badge/Stripe-Support-635BFF?style=for-the-badge&logo=stripe&logoColor=white)](https://buy.stripe.com/aFadR8gIaflgfQV6T4fw400)
