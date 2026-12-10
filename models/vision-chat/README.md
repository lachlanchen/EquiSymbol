# EquiSymbol Vision Chat

A Qwen3-VL-2B-Instruct decoder accepts a conversation and optional images. The local update learns from printed wordpieces at the input and predicts a 16 × 32 ink image before selecting each next piece. Text answers are decoded from the generated token IDs. The chat can also show the predicted pixels and the measured group and slot probabilities. [Workstation chat and training instructions](../../references/vision-chat.md)

The first accepted adaptation trained 888,497 parameters out of 2,128,420,529 with one RTX 4090 D. The 3.56 MB adapter requires the 2B-class pretrained backbone and the optical alphabet. In 33.54 minutes it processed all 15,294 supervised examples, including 2,072 translations presented as printed sentences. The board recorded 0.0808 kWh during optimization. PyTorch's peak allocated tensor memory over the fit and evaluation was 6.08 GiB. The GPU process also used driver and caching memory. [Pinned backbone and data assets](../../evidence/multimodal/assets.json) · [Training receipt](../../evidence/multimodal/rounds/4d1692e3e6a42f30e7344ea61ec710f07b118cad30b501ecc2dc152cf59012a3/result.json)

| First optical update, held test | Original | Fitted |
|---|---:|---:|
| Chart questions answered correctly | 17/24 | 17/24 |
| Science questions answered correctly | 18/24 | 19/24 |
| Printed translation character F2 | 0.314 | 0.309 |
| English instruction reference bits/token | 4.031 | 2.647 |
| Chinese instruction reference bits/token | 3.378 | 2.275 |
| Next-token ink intersection-over-union, pooled over visible tokens | 0.134 | 0.284 |

The raw visual predictions on the first two held translations recovered the generated token among the nearest visible atlas rows at 4/41 positions, versus 0/44 before training. The denominators differ because generation was free. These results establish a learned visual output and leave substantial room for improving its legibility. [Raw images and full free generations](../../evidence/multimodal/rounds/4d1692e3e6a42f30e7344ea61ec710f07b118cad30b501ecc2dc152cf59012a3/) · [Pixel-only nearest-shape reading](../../evidence/multimodal/free-ink.json)

The current adapter adds a second accepted update from the Kyoto Shuowen and WikiText-2 delivery. It trained for 758 updates on 2,020 new examples and 1,010 replayed examples in 6.31 minutes. New-material validation loss fell from 4.315 to 3.336 bits/token across 28 reserved examples. Science and chart accuracy together increased by one answer on the development panel. Pictured translation F2 changed by −0.0004. On the normal chat route a two-turn quantity correction preserved the colour and destination on both newly drawn ticket notes. The answer pixels and full responses are available. [Second training receipt](../../evidence/multimodal/rounds/7587d89bbd94bed4fa289785256a4ec1ecb702d42bfbd45c928c907059be3334/result.json) · [Two actual conversations](../../evidence/multimodal/http/dialogue-cpu.json) · [First release weights](https://github.com/lachlanchen/EquiSymbol/blob/ca556cc/models/vision-chat/adapter.safetensors)

The service restores the accepted adapter at this directory’s `adapter.safetensors` and identifies its SHA on every response. Each new training delivery starts from the most recent accepted weights. The corpus and its predecessor are recorded in its round receipt. The source glyphs are typeset with Noto Sans CJK SC. [Font notice](NOTICE-fonts.txt) · [Alphabet](alphabet.json) · [Complete training materials](../../references/training-materials.md)
