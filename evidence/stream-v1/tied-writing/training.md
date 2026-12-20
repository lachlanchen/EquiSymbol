# Eight layers for reading and writing

The visual writer completed **165,707 updates** on one RTX 4090 D. Each layer has two uses. The first pass looks across the pictured page, the second writes left to right. Four rank-32 changes per layer let the two uses differ. Both pass gradients into the shared weights. We initialized from the larger trained writer and used a fixed teacher during training. See the [design](protocol.md) and [initialization trial](preparation.md).

| Measurement | Observed |
|---|---:|
| Parameters updated | 18,959,718 |
| Request presentations | 34,164,584 |
| Supervised decisions | 2,004,016,578 |
| Draw decisions | 1,767,755,304 |
| Updates with gradient clipping | 90,267 |
| Run time | 21,303.06 s |
| Supervised decisions per wall second | 94,072 |
| Peak GPU allocation | 4.91 GiB |
| Peak host memory in the training group | 7.48 GiB |
| Swap in the training group | 0 B |
| Board energy | 6.245 MJ (1.735 kWh) |

A decision can draw a single mark, lift a run of marks, or perform a control operation. The counts include repeated training exposures. The board counter covers the whole card in the recorded session, excluding host power, data preparation, earlier training and evaluation. Its read interval differs slightly from the process clock.

The [independent check](terminal_check.json) read the 189 tensors from their binary header, verified all storage offsets and bytes, summed the 1,295 [logged intervals](curve.json) and compared the counts with the training schedule and [terminal receipt](fit.json). The 75,838,872 bytes of tensor values omit the file header, external cameras, spelling and other input assets. [Inference accounting](inventory.md) includes those components.

```sh
python -m research.tied_writing.check_terminal b2a7891afb783b485220a5698f27385fd278100156081211c2da5eab2894a0ab
```

The command requires the local checkpoint. This is a completed training record. The registered comparison uses the terminal state only and scores the actual output, including failures to stop.
