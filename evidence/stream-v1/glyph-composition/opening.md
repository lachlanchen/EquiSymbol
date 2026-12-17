# The same title and book with less repeated work

[Comparison design](execution.md) · [All timings](visit-time.json) · [Implementation](../../../equisymbol/measured_ink.py) · [Replay](../../../research/glyph_composition/timing.py)

The visual reader opened the same page or made the same unsuccessful lookup on **1,024 of 1,024 questions**. All boundaries, selected question pixels, article identities and returned page images matched. This retains 917 opened records, 864 correct and 107 missing. The maximum difference in either of the top two probabilities against the earlier archived predictions was 0.000242.

| One CPU core, after warmup | Original | Reused optical measurements | Ratio |
|---|---:|---:|---:|
| Median time for one question | 731.07 ms | 10.97 ms | 66.66× |
| Median time for 32 questions | 24.763 s | 0.347 s | 71.28× |

The timer started from question ink and ended when the book record and its pictures had been rendered or the lookup had failed. All 192 calls in three alternating passes over 32 questions had matching selections and returns. This qualifies the faster title reader. It measures opening a book. It does not include answer generation, free-form handwriting or a comparison with a large language model.

All 142,186 marks here were exact matches to a table of 28,534 printed shapes. The 14,609,440-byte file took 1.78 seconds to restore. Expanded numeric rows alone take 43,828,224 bytes. Unfamiliar shapes still require the original optical encoder and can be more expensive. The full verification took 138.94 seconds, including the older reader's timed passes, with a peak of 1,254,805,504 bytes and no swap.

A [counterexample](../../../research/glyph_composition/test_memory.py) explains why the table checks original pixels. Two distinct uniform colour patches lose all contrast under local background removal. The reader measures the same empty patch for both in a single batch. The writer can still keep the source rectangles distinct, count their appearances and return the right pixels. Batch shape can also affect numerical rounding. Agreement is an empirical result on this input set.
