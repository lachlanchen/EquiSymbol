# What a smaller pointer changes on the page

The [full second emission](../) took about 1.03 seconds per question on one CPU core with the writer and index loaded, compared with 1.00 second for the draft alone. Ordinary four-dimensional compression changed 354 of the 638 chosen glyphs. It saved about 15 milliseconds per question relative to the full layer in these runs.

## Two notions of stability

On the first 64 earlier lookups the writer took 1,213 actions. Of 712 drawings, the shared gate kept 74 drawings and converted 638 to one-cell copies. The full and compressed pointers chose the same position on 284 copies. For each of the 354 differing positions the image also changed. The first disagreement was at decision 2 of question 0, at source positions 4 and 7. All indices are zero-based.

We allowed each score to move independently between its two measured values. Under this stronger perturbation, [the exact interval test](invariance.md) certified 269 fixed addresses and **271 fixed images**. At two decisions every possible winner showed the same image even though its location could change. For the other cases the verifier explicitly constructed and checked 736 rival witnesses across the two tests. These counterexamples belong to the score boxes. They may not be produced by either model.

## Inference and storage

The [measurement](result.json) includes 67,740 input cells counted as question, separator and page, and 10,700 emitted cells for the full variant. It retains responses from wrong lookups. Each warm pass processed all 64 in order, one question at a time. The three passes used cyclic method order and included lookup and visual generation. All 576 answers and stops matched the corresponding GPU archive. The combined restore took 0.607 seconds. Six additional CLI processes each read a question stream from disk and wrote the answer to a fresh directory.

| Method | Median warm pass (s) | First English process (s) | First Chinese process (s) | Project files (bytes) |
|---|---:|---:|---:|---:|
| Draft | 63.92 | 3.21 | 3.31 | 566,548,764 |
| Full | 66.21 | 2.68 | 3.08 | 566,891,606 |
| Ordinary rank four | 65.27 | 2.87 | 2.98 | 566,574,150 |

The two cold observations per method provide examples only. Fresh process peaks ranged from 957,772 to 963,988 KiB. The full method used 323,449,728 bytes for the private dictionary and pictures, 242,800,137 for weights and other data, and 641,741 for imported project source. This inventory excludes the Python environment, system libraries and temporary files. Its size reflects all accessed files, not the memory occupied by a single request.

The first attempt stopped during file accounting because Torch exposed a module name without a corresponding source file. The [replay script](../../../../../../../../research/replay_ilm_refinement.py) now counts only physical files and measured the complete [registered schedule](protocol.md) from the start. The successful process used one CPU core for 678.9 seconds elapsed and no swap. No target grades entered the timing or stability test.
