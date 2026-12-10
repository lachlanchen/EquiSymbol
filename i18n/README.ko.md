[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# Radial Spaces Learning

파이썬 코드의 다음 토큰을 제안하는 소형 언어 모델입니다. 방사형 출력층은 토큰을 그룹과 공유 슬롯으로 표현합니다. 인과적 트랜스포머는 이 분포를 앞 문맥의 복사 확률 및 두 빈도표와 결합합니다.

RTX 4090 D 한 장으로 훈련했습니다. 테스트 위치 352,178개에서 매개변수 274,117개의 방사형 모델은 퍼플렉서티 28.14, 매개변수 451,237개의 평면 모델은 24.91을 기록했습니다. CPU에서 방사형 모델의 점수를 재현했습니다.

[PDF](../paper/main.pdf) · [API](../references/rerun.md) · [Research protocol](../research/protocol.md) · [Materials](../references/materials.md) · [Conversation](../references/conversation.md) · [GPU](../evidence/gpu.json) · [CPU](../evidence/cpu-replay.json) · [Citation](../CITATION.cff)

복제한 저장소에서 실행하세요. API는 시작할 때 가중치를 한 번 불러옵니다. 생성된 파이썬 코드에 문법 오류가 있을 수 있습니다.

```sh
python -m pip install -r requirements.txt
python -m radial.runtime 'from collections import ' --seed 341
python -m uvicorn radial.api:app --host 127.0.0.1 --port 8178
```

[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/lachlanchen)
[![LazyingArt Support](https://img.shields.io/badge/LazyingArt-Support-0EA5E9?style=for-the-badge)](https://chat.lazying.art/donate)
[![PayPal Support](https://img.shields.io/badge/PayPal-Support-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/RongzhouChen)
[![Stripe Support](https://img.shields.io/badge/Stripe-Support-635BFF?style=for-the-badge&logo=stripe&logoColor=white)](https://buy.stripe.com/aFadR8gIaflgfQV6T4fw400)
