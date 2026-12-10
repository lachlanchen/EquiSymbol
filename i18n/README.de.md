[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# Radial Spaces Learning

Ein kleines Sprachmodell für Vorschläge zum nächsten Token in Python-Code. Der radiale Ausgabekopf bildet jedes Token auf eine Gruppe und einen gemeinsamen Platz ab. Der kausale Transformer kombiniert diese Verteilung mit Kopien aus dem Präfix und zwei Häufigkeitstabellen.

Das Training lief auf einer RTX 4090 D. Bei 352.178 Testpositionen erreichte das radiale Modell mit 274.117 Parametern eine Perplexität von 28,14. Das flache Modell mit 451.237 Parametern erreichte 24,91. Eine CPU-Auswertung bestätigte das radiale Ergebnis.

[PDF](../paper/main.pdf) · [API](../references/rerun.md) · [Research protocol](../research/protocol.md) · [Materials](../references/materials.md) · [Conversation](../references/conversation.md) · [GPU](../evidence/gpu.json) · [CPU](../evidence/cpu-replay.json) · [Citation](../CITATION.cff)

Die Befehle im geklonten Repository ausführen. Der Dienst lädt die Gewichte beim Start. Generierter Python-Code kann Syntaxfehler enthalten.

```sh
python -m pip install -r requirements.txt
python -m radial.runtime 'from collections import ' --seed 341
python -m uvicorn radial.api:app --host 127.0.0.1 --port 8178
```

[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/lachlanchen)
[![LazyingArt Support](https://img.shields.io/badge/LazyingArt-Support-0EA5E9?style=for-the-badge)](https://chat.lazying.art/donate)
[![PayPal Support](https://img.shields.io/badge/PayPal-Support-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/RongzhouChen)
[![Stripe Support](https://img.shields.io/badge/Stripe-Support-635BFF?style=for-the-badge&logo=stripe&logoColor=white)](https://buy.stripe.com/aFadR8gIaflgfQV6T4fw400)
