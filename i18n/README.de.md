[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## Visuelles Sprachmodell

EquiSymbol Native wurde von Grund auf auf einer RTX 4090 D trainiert. Das Modell mit 21,05 Millionen Parametern liest Text und Bilder direkt im Browser. Auf neuen Artikeln stieg die Zahl exakt beantworteter Fragen im Englischen von 5 auf 14 von 64 und im Chinesischen von 4 auf 7 von 64. Das Konfidenzintervall für den chinesischen Zuwachs schließt null ein. [Chat öffnen](https://lachlan.lazying.art/EquiSymbol/chat/) · [Ergebnisse](../evidence/native-grounded-v1/reading/result.json)

## Zweisprachiger Chat auf einer GPU

EquiSymbol passt einen chinesisch-englischen Decoder auf einer GPU an. Er liest die Form von Wortteilen und sagt Pixel für den nächsten Wortteil voraus. Der lokale Chat verarbeitet Text und Bilder und zeigt die Wahrscheinlichkeiten der ausgegebenen Symbole. [Chat und Training](../references/vision-chat.md) · [Daten und Quellen](../references/training-materials.md)

[EquiSymbol Micro · 1.03M](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [MiniMind · 6.14M](../models/minimind-factored/README.md) · [PDF](../paper/tenfold.pdf)

## Eine Geschichte schreiben

Gib einen englischen Anfang ein. Der Browser lädt die Gewichte und schreibt auf deinem Gerät weiter. Die Grafik zeigt die Wahrscheinlichkeit jeder Symbolgruppe. Ein anderer Startwert ergibt eine andere Fortsetzung.

**[Schreibwerkstatt öffnen](https://lachlan.lazying.art/EquiSymbol/)** · [Ergebnisse, Kosten und Grenzen](../references/full-stories.md)

[![Modell öffnen](../evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

**Ergebnisse auf einer GPU** · bits / UTF-8 byte ↓

| Modell | Englische Geschichten (512) | Wikipedia (60) |
|---|---:|---:|
| EquiSymbol | 0.447 | 3.634 |
| Softmax, gleiche Blöcke | 0.443 | 3.770 |
| Softmax, gleiche Modellgröße | 0.459 | 3.739 |
| Qwen3-0.6B | 0.763 | 1.157 |

[Vollständige Studie](../references/full-stories.md) · [PDF](../paper/equisymbol-stories.pdf)

## Funktionsweise

EquiSymbol gibt den Zeichen eines endlichen Alphabets äquidistante Identitäten und eine gleichmäßige neutrale Verteilung. Ein kausaler Transformer lernt die Wahrscheinlichkeiten im Kontext. Der kompakte Kopf wählt eine Gruppe und ein Zeichen darin. Der Vergleich mit flachem Softmax verwendet dieselben Beispiele auf derselben GPU.

## Experimente

Der Erzählversuch bewertet das Radialmodell, das flache Vergleichsmodell und Qwen3-0.6B anhand derselben englischen UTF-8-Texte. Frühere Versuche mit Wikipedia und Python verwenden drei Startwerte. Der Leseadapter verwendet ein eingefrorenes Qwen-Modell.

[TinyStories](../evidence/extended/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

## Auf der CPU ausführen

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23
```

## Theorie und Quellen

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
