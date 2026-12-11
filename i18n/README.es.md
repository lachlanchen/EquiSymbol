[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## Modelo de lenguaje visual

EquiSymbol Native se entrenó desde cero en una RTX 4090 D. Sus 21,05 millones de parámetros procesan texto e imágenes en el navegador. En artículos nuevos, las respuestas exactas pasaron de 5 a 14 de 64 en inglés y de 4 a 7 de 64 en chino. El intervalo de confianza de la mejora en chino incluye el cero. [Abrir el chat](https://lachlan.lazying.art/EquiSymbol/chat/) · [Resultados](../evidence/native-grounded-v1/reading/result.json)

## Chat bilingüe en una GPU

EquiSymbol adapta un decodificador chino-inglés que lee la forma de los fragmentos de palabra y predice sus píxeles antes de elegir el siguiente fragmento. El chat local acepta texto e imágenes y muestra las probabilidades de los símbolos generados. [Chat y entrenamiento](../references/vision-chat.md) · [Datos y referencias](../references/training-materials.md)

[EquiSymbol Micro · 1.03M](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [MiniMind · 6.14M](../models/minimind-factored/README.md) · [PDF](../paper/tenfold.pdf)

## Escribe un cuento

Escribe la primera frase en inglés. El navegador descarga los pesos y genera la continuación en tu equipo. El gráfico muestra la probabilidad de cada grupo. Cambia la semilla para obtener otro final.

**[Abrir el taller de cuentos](https://lachlan.lazying.art/EquiSymbol/)** · [Resultados, costes y limitaciones](../references/full-stories.md)

[![Abrir el modelo](../evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

**Resultados en una GPU** · bits / UTF-8 byte ↓

| Modelo | Cuentos en inglés (512) | Wikipedia (60) |
|---|---:|---:|
| EquiSymbol | 0.447 | 3.634 |
| Softmax, mismos bloques | 0.443 | 3.770 |
| Softmax, tamaño equivalente | 0.459 | 3.739 |
| Qwen3-0.6B | 0.763 | 1.157 |

[Estudio completo](../references/full-stories.md) · [PDF](../paper/equisymbol-stories.pdf)

## Cómo funciona

EquiSymbol asigna identidades equidistantes a un alfabeto finito y parte de una distribución neutra uniforme. Un Transformer causal aprende probabilidades condicionadas por el contexto. La salida compacta escoge un grupo y luego un símbolo. El modelo con softmax plano usa los mismos ejemplos y la misma GPU.

## Experimentos

El estudio de cuentos compara la generación en inglés con la salida plana y con Qwen3-0.6B sobre los mismos bytes UTF-8. Los ensayos anteriores en Wikipedia y Python incluyen tres semillas. El adaptador de lectura usa un Qwen congelado.

[TinyStories](../evidence/extended/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

## Ejecutar en CPU

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23
```

## Teoría y fuentes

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
