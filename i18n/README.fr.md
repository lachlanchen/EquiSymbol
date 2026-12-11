[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## Modèle de langage visuel

Entraîné de zéro sur une RTX 4090 D, EquiSymbol Native lit le texte et les images dans le navigateur avec 21,05 millions de paramètres. Sur de nouveaux articles, les réponses exactes sont passées de 5 à 14 sur 64 en anglais et de 4 à 7 sur 64 en chinois. En chinois, l’intervalle de confiance du gain comprend zéro. [Ouvrir le chat](https://lachlan.lazying.art/EquiSymbol/chat/) · [Résultats](../evidence/native-grounded-v1/reading/result.json)

## Dialogue bilingue sur un seul GPU

EquiSymbol adapte un décodeur chinois–anglais qui lit la forme des fragments de mots et prédit leurs pixels avant de choisir le fragment suivant. Le dialogue local accepte du texte et des images et affiche les probabilités des symboles générés. [Dialogue et entraînement](../references/vision-chat.md) · [Données et références](../references/training-materials.md)

[EquiSymbol Micro · 1.03M](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [MiniMind · 6.14M](../models/minimind-factored/README.md) · [PDF](../paper/tenfold.pdf)

## Écrire une histoire

Donnez la première phrase en anglais. Le navigateur télécharge les poids et produit la suite sur votre appareil. Le graphique indique la probabilité de chaque groupe de symboles. Changez la graine pour lire une autre fin.

**[Ouvrir l’atelier](https://lachlan.lazying.art/EquiSymbol/)** · [Résultats, coûts et limites](../references/full-stories.md)

[![Ouvrir le modèle](../evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

**Résultats sur un GPU** · bits / UTF-8 byte ↓

| Modèle | Contes en anglais (512) | Wikipédia (60) |
|---|---:|---:|
| EquiSymbol | 0.447 | 3.634 |
| Softmax, mêmes blocs | 0.443 | 3.770 |
| Softmax, taille comparable | 0.459 | 3.739 |
| Qwen3-0.6B | 0.763 | 1.157 |

[Étude complète](../references/full-stories.md) · [PDF](../paper/equisymbol-stories.pdf)

## Fonctionnement

EquiSymbol attribue à chaque symbole d’un alphabet fini une identité équidistante et une probabilité neutre uniforme. Un Transformer causal apprend les probabilités selon le contexte. La tête compacte choisit un groupe puis un symbole. Le témoin à softmax plat utilise les mêmes exemples sur le même GPU.

## Expériences

L’étude compare les continuations en anglais du modèle radial, du témoin plat et de Qwen3-0.6B sur le même texte UTF-8. Les expériences antérieures sur Wikipédia et Python comprennent trois graines. L’adaptateur de lecture utilise un modèle Qwen gelé.

[TinyStories](../evidence/extended/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

## Exécuter sur CPU

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23
```

## Théorie et sources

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
