# Reading a table after two numbers change places

[Design](protocol.md) · [Page construction](data.json) · [Geometry](theory.md) · [Generation](writing.json) · [Reconstruction](closed.json) · [Scores](result.json) · [Independent recount](recount.json) · [Runnable reader](../../../equisymbol/language.py)

The larger visual field gave 59 correct pairs out of 64, up from 38 at the usual setting with identical Ink weights. With a smaller field, trimming the margins alone performed as well as shortening the internal gaps. The latter change failed both requirements for adoption.

We printed 16 complete table pages of [Luo and colleagues' PURO-2B, version 2](https://arxiv.org/abs/2608.27370v2). On each page we selected two numbers and asked about each in both English and Chinese. We then exchanged the two numbers in the photograph and asked the identical questions again. A pair requires two exact readings with natural stops. All 640 calls ended naturally. The original and edited views share a question. Resampling whole pages preserves that dependence.

| Reader | Original /64 | Swapped /64 | Both /64 | Both EN /32 | Both ZH /32 | Page positions per call | Model seconds for 128 calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original |49|52|45|22|23|875|117.2|
| Ink |43|50|38|18|20|875|121.4|
| Ink with margins trimmed |52|58|48|24|24|858.5|113.0|
| Ink with shorter gaps |52|56|48|24|24|873.4|111.2|
| Ink with a larger field |61|62|59|29|30|2,520|195.9|

Shorter gaps used 65.3% fewer page positions than the larger field. The cost was 17.2 percentage points of paired accuracy (95% page bootstrap interval −28.1 to −6.3). The difference from unchanged Ink was +15.6 points (0 to +32.8), and from trimming margins alone 0 (−18.8 to +17.2). The geometric upper limit on resolution was attained in 28 of 32 packed views and missed by one scale tick in the other four. A bound on resolution cannot guarantee that the model reads a number correctly.

Times exclude loading and preparing the 32 views. The geometry preserves the original marks before downsampling. The numbers come from hand-selected cells in a single paper. Neither transferring this gain to another document nor the speed of an entire application has been established. For dense documents try `reader.ask(question, page=photo, arm="ink", budget=2560)` inside [open_model](../../../equisymbol/language.py). It shares its weights with the default 896-position Ink view. One RTX 4090 D served all conditions.

The [ten public turns](examples/) are separate interface checks. They include sending pictures, typing, sending native IDs, reading an answer again and a mistaken order of two historical drawings.
