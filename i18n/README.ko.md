[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## 시각 언어 모델

EquiSymbol Native는 RTX 4090 D 한 장으로 처음부터 학습한 2,105만 매개변수 모델입니다. 브라우저에서 글과 이미지를 읽습니다. 새 지문에서 정확히 맞힌 답은 영어 64문항 중 5개에서 14개로, 중국어 64문항 중 4개에서 7개로 늘었습니다. 중국어 개선 폭의 신뢰구간에는 0이 포함됩니다. [채팅 열기](https://lachlan.lazying.art/EquiSymbol/chat/) · [평가 결과](../evidence/native-grounded-v1/reading/result.json)

## GPU 한 장으로 학습하는 중국어·영어 대화 모델

EquiSymbol은 단어 조각의 모양을 읽고 다음 토큰을 선택하기 전에 그 픽셀을 예측합니다. 로컬 채팅에서 텍스트와 이미지를 입력하고 실제로 생성한 토큰의 확률을 확인할 수 있습니다. [채팅과 학습](../references/vision-chat.md) · [데이터와 참고 자료](../references/training-materials.md)

[EquiSymbol Micro · 1.03M](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [MiniMind · 6.14M](../models/minimind-factored/README.md) · [PDF](../paper/tenfold.pdf)

## 이야기 쓰기

영어로 첫 문장을 써 보세요. 브라우저가 학습된 가중치를 내려받아 기기에서 이야기를 이어 씁니다. 그림에는 기호 그룹의 확률이 표시됩니다. 난수 시드를 바꾸면 다른 결말을 읽을 수 있습니다.

**[이야기 작업실 열기](https://lachlan.lazying.art/EquiSymbol/)** · [결과와 비용 및 한계](../references/full-stories.md)

[![모델 열기](../evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

**단일 GPU 평가** · bits / UTF-8 byte ↓

| 모델 | 영어 이야기 (512) | 위키백과 (60) |
|---|---:|---:|
| EquiSymbol | 0.447 | 3.634 |
| Softmax, 같은 블록 | 0.443 | 3.770 |
| Softmax, 비슷한 매개변수 수 | 0.459 | 3.739 |
| Qwen3-0.6B | 0.763 | 1.157 |

[연구 결과](../references/full-stories.md) · [PDF](../paper/equisymbol-stories.pdf)

## 모델의 원리

EquiSymbol은 유한한 알파벳의 기호마다 거리가 같은 식별 코드를 주고 중립 상태에서 균등 확률을 부여합니다. 인과적 Transformer가 문맥에 따라 다음 단어의 확률을 학습합니다. 작은 출력층은 그룹과 그 안의 기호를 선택하며 평탄한 소프트맥스 대조군은 같은 GPU와 훈련 예시를 사용합니다.

## 실험

영어 이야기에서 자체 학습한 방사형 모델, 기존 출력층 및 공개 Qwen3-0.6B 모델을 같은 UTF-8 문장으로 평가했습니다. 이전 위키백과 및 Python 실험에는 세 가지 시드를 사용했습니다. 별도 독해 어댑터는 동결한 Qwen을 사용합니다.

[TinyStories](../evidence/extended/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

## CPU에서 실행

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23
```

## 이론과 자료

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
