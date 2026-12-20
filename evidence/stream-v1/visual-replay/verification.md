# Verification of the saved limit

The first timing process at [0fdaccea](https://github.com/lachlanchen/EquiSymbol/blob/0fdaccea/research/visual_replay/panel.py) completed four alternating passes on the frozen reader. It failed on reading the saved packets for the first model. The reply record lacked the request's length limit. Without it the last packet alone cannot establish a legitimate cap. No complete measurement was released. The process took 462 seconds (461.761 CPU seconds), including this failed verification.

| Pass | Ordinary seconds | Replay seconds | Matching timed replies |
|---|---:|---:|---:|
| 1 | 55.869 | 34.161 | 104/104 |
| 2 | 52.459 | 34.134 | 104/104 |
| 3 | 56.588 | 34.613 | 104/104 |
| 4 | 53.607 | 34.210 | 104/104 |

Each pass contained 4,381 decisions per implementation. The complete local log has SHA-256 `7ac713fa538b28c47d524d5b68efb37561a7013307e23a2cfebc11b0c106603c`.

Every archive now includes the original limit of 96, 160 or 256 decisions. A CPU check saved and reread all 104 earlier single replies for these two readers, matching the original packets, boundaries, ties, text and stops. The timed computation and model code are unchanged. Repeat both full models in one run and keep the timings above separate.
