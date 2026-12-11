[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## نموذج لغوي بصري

دُرّب EquiSymbol Native من الصفر على بطاقة RTX 4090 D واحدة. يقرأ النموذج النصوص والصور في المتصفح باستخدام 21.05 مليون معامل. في اختبار على مقالات جديدة، ارتفع عدد الإجابات المطابقة من 5 إلى 14 من أصل 64 بالإنجليزية، ومن 4 إلى 7 من أصل 64 بالصينية. يشمل فاصل الثقة للتحسن في الصينية الصفر. [فتح المحادثة](https://lachlan.lazying.art/EquiSymbol/chat/) · [النتائج](../evidence/native-grounded-v1/reading/result.json)

## محادثة ثنائية اللغة على بطاقة رسومية واحدة

يكيّف EquiSymbol نموذجًا للصينية والإنجليزية يقرأ شكل أجزاء الكلمات ويتنبأ ببكسلات الجزء التالي قبل اختياره. تقبل واجهة المحادثة المحلية النصوص والصور وتعرض احتمالات الرموز التي ولّدها النموذج. [المحادثة والتدريب](../references/vision-chat.md) · [البيانات والمراجع](../references/training-materials.md)

[EquiSymbol Micro · 1.03M](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [MiniMind · 6.14M](../models/minimind-factored/README.md) · [PDF](../paper/tenfold.pdf)

## اكتب قصة

اكتب أول جملة بالإنجليزية. ينزّل المتصفح الأوزان المدرّبة ويكتب بقية القصة على جهازك. يعرض الرسم احتمال كل مجموعة من الرموز، ويمكنك تغيير البذرة لقراءة نهاية أخرى.

**[افتح ورشة القصص](https://lachlan.lazying.art/EquiSymbol/)** · [النتائج والتكلفة والحدود](../references/full-stories.md)

[![عرض النموذج](../evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

**نتائج بطاقة واحدة** · bits / UTF-8 byte ↓

| النموذج | القصص الإنجليزية (512) | مقتطفات ويكيبيديا (60) |
|---|---:|---:|
| EquiSymbol | 0.447 | 3.634 |
| Softmax بنفس البنية | 0.443 | 3.770 |
| Softmax بعدد معاملات مماثل | 0.459 | 3.739 |
| Qwen3-0.6B | 0.763 | 1.157 |

[الدراسة](../references/full-stories.md) · [PDF](../paper/equisymbol-stories.pdf)

## كيف يعمل النموذج

يمنح EquiSymbol رموز الأبجدية المحدودة هويات متساوية المسافة وتوزيعاً محايداً منتظماً. يتعلم المحوّل السببي احتمالات الكلمات حسب السياق. تختار طبقة الإخراج المدمجة مجموعة ثم رمزاً منها. يتدرب النموذج التقليدي ذو الإخراج المسطح على الأمثلة نفسها وعلى بطاقة الرسوم نفسها.

## التجارب

نقارن إكمال القصص الإنجليزية باستخدام النموذج الشعاعي والإخراج المسطح ونموذج Qwen3-0.6B المفتوح على نصوص UTF-8 نفسها. شملت تجارب ويكيبيديا وبايثون السابقة ثلاث بذور عشوائية. يستخدم محوّل فهم المقروء نموذج Qwen ثابت الأوزان.

[TinyStories](../evidence/extended/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

## التشغيل على المعالج المركزي

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23
```

## النظرية والمصادر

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
