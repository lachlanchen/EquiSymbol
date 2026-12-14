# A visual context model with a visible intermediate output

The [source rule](preparation.md) and [architecture and objective](budget.md) preceded corpus expansion and all updates. The source receipt counts 9,258,002 documents, 14,692,328,578 scalar positions and 19,155,255 windows. The main purpose is to test whether an encoder trained directly on a stream of pictures can restore a missing picture and transfer to answering questions by returning a region of the original. Names for the concealed pictures supply supervision. No teacher language model supplies hidden states or text. The input to the encoder contains optical measurements and structural positions. We have no basis for equating a successful reconstruction with open conversation.

## Protocol

* Fix a single run from random initialization. Use the final iterate, even if an earlier evaluation is better. The frozen camera and cached per-face observations precede the first update. The [source receipt](source.json) gives the number of typed shapes outside the calibration alphabet. A reversible pattern for a character without an outline does not constitute a historical drawing.
* Compute the per-update charge as the larger of the mean and median over 48 steady optimizer steps. Use the fastest eligible measured configuration. Round down to a multiple of 256 updates. Keep the smaller of nine hours at the measured rate and 7/6 of the eligible window count. No partial batch. The [schedule](../../../research/stream_page_schedule.py) fixes the following design before training. Without full coverage take the entire reference shelf and early books, then allocate all other windows by capacity and the published relative weights. With full coverage use additional review first on the reference shelf and early books, then Chinese and English Wikipedia and Chinese general material. A review page occurs at most twice. PCG64 seed 8122701 determines the order before the first update. Exposures count structural slots separately from actual targets. The same 128 windows and assignment of masks can be used on a single board at the chosen microbatch width.
* Fused AdamW with coefficients 0.9 and 0.95, weight decay 0.1 on matrices and zero on vectors, global norm clipped to one. Increase the rate linearly to 0.0008 over 1,536 updates, then follow a cosine to 0.000064. Use BF16 autocast, FP32 optimizer and parameters. Preserve complete optimizer state every 2,048 updates and immutable weights at 1,024, the quarter boundaries and the end. Monitor finite gradients continuously and compare whole-parameter hashes across workers at export. There is no adaptation to the development curve. Preserve faults and resume from the last signed optimizer boundary. A timing or numerical failure requires a new recorded decision. Limit elapsed time to 10.5 hours and use 17 GiB host RAM and no swap. The energy counters include other activity on the physical boards.
* Before the first update and at 64, 256, 1,024, every 2,048 and the end, score the same up to 64 development windows per collection selected uniformly without replacement with PCG64 seed 8122702. Keep each input view and withheld set fixed across checkpoints. Compare initial and final exact joint names, bits per hidden scalar and mean square error in ink intensities. Report pooled and collection-specific evidence. Report visible reconstruction and naming the actual target image separately. The test partitions stay closed.
* The initial operational decision requires a reduction in all three pooled errors (name, bits and ink) and in hidden-character bits on the reference shelf. Under replay, literal image bytes saved after quantization must reproduce their original code choices at the same precision. Failure retains the frozen earlier reader and requires diagnosing the output before release. A pass qualifies an **optional** restoration mode and a separate measured transfer test. No article or demonstration should infer useful word completion from accuracy on visible probes. The comparison with the same network trained on the downstream task from scratch needs its own registered data, cost and endpoints.

## Timed choice

| Boards | Microbatch windows | Median seconds per update | Mean seconds | Peak allocated per board, GiB |
| ---: | ---: | ---: | ---: | ---: |
| [1](preflight-1-32.json) | 32 | .12000 | .12106 | 2.98 |
| [1](preflight-1-64.json) | 64 | .11065 | .11157 | 4.84 |
| [2](preflight-2-32.json) | 32 | .10007 | .10015 | 3.27 |
| [2](preflight-2-64.json) | 64 | .07349 | .07496 | 4.98 |

The two-board, 64-window case met the timing rule. At the training clock the budget is limited by coverage. Use 174,592 updates with 22,347,776 windows. All 19,155,255 windows enter once, including 95,181 shelf pages and 40,160 early-book pages. Another 3,192,521 enter the review. Together these provide 17,163,091,968 slots including edge and padding markers. The estimated optimization time is 3.64 hours at this throughput. The observation cache removes the need to run the optical network at every position. The origin of each printed shape, source expansion and optical cache time must be counted separately. A higher rate of glyph slots than language tokens does not imply a higher rate of processing documents.

Run from the repository root after preparing the local holdings. The invocation uses the exact version of this file and the corpus receipt.

```bash
source_pin=$(sha256sum evidence/stream-v1/page-encoder/source.json | cut -d ' ' -f 1)
method_pin=$(sha256sum evidence/stream-v1/page-encoder/method.md | cut -d ' ' -f 1)
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 NCCL_P2P_DISABLE=1 \
  python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m research.train_stream_pages "$source_pin" 64 "$method_pin"
```

The single-board path uses `CUDA_VISIBLE_DEVICES=0 python -m research.train_stream_pages` with the same arguments in a new working copy. Do not run it against an existing schedule for two devices. It computes its own time limit from the corresponding one-board receipt.
