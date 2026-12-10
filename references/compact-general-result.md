# Bilingual dialogue after tenfold compression

A complete single-card run trained 6,179,584 parameters on 157,468 dialogue examples and 14,884,573 supervised next-token targets. It took 494.5 seconds through release and evaluation on one RTX 4090 D. The independently restored full MiniMind ancestor has 63,912,192 parameters. The compressed checkpoint, trained with real token shape inputs and a group/slot readout, can be restored from the [released weights](../models/compact-general/release.json). Its exact training schedule and measured allocation are in the [run receipt](../evidence/compact-general/run.json).

| Held reference loss (bits/token, lower is better) | English Dolly | Chinese CrossWOZ |
|---|---:|---:|
| Compressed parent | 5.718 | 7.097 |
| Trained compact model | 4.880 | 2.672 |
| Same trained model, shape input disabled | 4.918 | 2.703 |
| Full MiniMind ancestor | 3.825 | 5.278 |

The English cohort has 128 held prompt groups. The Chinese cohort has 64 held conversations with multiple turns. Conditioning uses the reference history. Disabling the shape input increases token loss in both domains. This intervention measures the dependence of these particular weights on shape input. The comparison with full MiniMind also includes different training histories. [Compact model](../evidence/compact-general/average-test.json) · [Shape input disabled](../evidence/compact-general/average-without-ink-test.json) · [Full ancestor](../evidence/compact-general/full-teacher-test.json)

On Belebele, each of 64 source URLs was tested in English and Chinese with the four choices in their original and reversed order. The compact checkpoint gave the correct choice in both orders on 0/64 English and 2/64 Chinese items. Qwen3-0.6B achieved 13/64 and 16/64 on the same items. On the freely generated English-to-Chinese probe the compact model repeated the English source. The compressed model can serve as a low-memory reference; the stronger vision-language backbone supplies the primary chat system. [Registered comparison](../research/compact-reading-protocol.md) · [All four checkpoints](../evidence/compact-general/reading.json) · [Unedited free generations](../evidence/compact-general/student-reading.json)
