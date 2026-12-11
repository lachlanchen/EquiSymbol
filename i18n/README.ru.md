[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## Визуально-языковая модель

EquiSymbol Native обучена с нуля на одной RTX 4090 D. Модель с 21,05 млн параметров читает текст и изображения в браузере. На новых статьях число точных ответов выросло с 5 до 14 из 64 для английского и с 4 до 7 из 64 для китайского. Доверительный интервал прироста для китайского включает ноль. [Открыть чат](https://lachlan.lazying.art/EquiSymbol/chat/) · [Результаты](../evidence/native-grounded-v1/reading/result.json)

## Двуязычная модель на одном GPU

EquiSymbol адаптирует китайско-английский декодер, который читает начертание частей слов и предсказывает пиксели перед выбором следующего токена. Локальный чат принимает текст и изображения и показывает вероятности сгенерированных токенов. [Чат и обучение](../references/vision-chat.md) · [Данные и источники](../references/training-materials.md)

[EquiSymbol Micro · 1.03M](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [MiniMind · 6.14M](../models/minimind-factored/README.md) · [PDF](../paper/tenfold.pdf)

## Написать рассказ

Введите первое предложение на английском. Браузер загрузит веса и продолжит текст на вашем устройстве. График показывает вероятности групп символов. Измените начальное число, чтобы получить другую концовку.

**[Открыть мастерскую](https://lachlan.lazying.art/EquiSymbol/)** · [Результаты, затраты и ограничения](../references/full-stories.md)

[![Открыть модель](../evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

**Результаты на одной видеокарте** · bits / UTF-8 byte ↓

| Модель | Английские рассказы (512) | Википедия (60) |
|---|---:|---:|
| EquiSymbol | 0.447 | 3.634 |
| Softmax, те же блоки | 0.443 | 3.770 |
| Softmax, близкое число параметров | 0.459 | 3.739 |
| Qwen3-0.6B | 0.763 | 1.157 |

[Полное исследование](../references/full-stories.md) · [PDF](../paper/equisymbol-stories.pdf)

## Как устроена модель

EquiSymbol задаёт равноудалённые коды конечного алфавита и равномерное нейтральное распределение. Каузальный Transformer учится предсказывать слова по контексту. Компактная выходная голова выбирает группу и символ внутри неё. Контрольная модель с плоским softmax обучается на тех же примерах на той же видеокарте.

## Эксперименты

На английских рассказах сравниваются радиальная модель, плоская модель и открытая Qwen3-0.6B. Все получают одни и те же тексты UTF-8. Предыдущие эксперименты с Википедией и Python включают три случайных зерна. Адаптер для чтения использует замороженную Qwen.

[TinyStories](../evidence/extended/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

## Запуск на CPU

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23
```

## Теория и источники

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
