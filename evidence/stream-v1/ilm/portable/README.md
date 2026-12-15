# Running the page reader without the training libraries

A fresh invocation took **1.24 seconds** with the stand-alone CPU path, down from **2.35 seconds**. The median peak resident size fell from 520.5 MiB to 71.9 MiB. These costs include opening Python, restoring the visual weights, compiling the native kernel, preparing the inputs and writing the answer files. They describe short command-line jobs on one Linux machine. Repeated calls in the same process have different costs.

| Reader | Median seconds | Slowest seconds | Median peak MiB | Largest peak MiB | Imported Torch |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Earlier](https://github.com/lachlanchen/EquiSymbol/tree/2489fca) | 2.346 | 3.224 | 520.5 | 674.5 | 36/36 |
| [Portable](https://github.com/lachlanchen/EquiSymbol/tree/822bb51) | 1.239 | 2.092 | 71.9 | 215.8 | 0/36 |

The [protocol](protocol.md) compares three alternating runs of twelve matched inputs. Each of the [four authored examples](../) used its original glyph streams, framed pictures and one additional input method. Across the four, these were native token IDs, Qwen byte merges, external fragments one byte at a time and a UTF-8 file. The table gives the median of the twelve within-input medians. The maxima include all runs. The OS can cache files. We used each new program's Linux `VmHWM` for resident size. The separate fork-inclusive counter retained the benchmark driver's 1,054,492 KiB peak in both groups.

All 72 timed records and 12 further reads with Torch imports blocked matched the original answers and output file hashes. That includes the three incorrect person selections. The separate [interface replay](interface.json) also reproduced the writer, original pictures, address recovery and covered-site tests. The training and writing commands still use Torch. A Qwen token input needs the corresponding merge data and tokenizer library. No Qwen network or remote inference is used in this comparison.

See [installation requirements](../../../../requirements-ink.txt), the [benchmark](../../../../research/bench_ilm_portable.py) and the [complete records](result.json). The full check used one CPU core, 1,335,132,160 peak cgroup bytes and zero swap.
