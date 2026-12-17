# Carrying a visual page reader between machines

[Study design](protocol.md) · [File sizes](pack.json) · [Installer](../../../research/reader_storage/unpack_reader.py) · [CPU projection](deployment.md) · [Reading comparison](result.json)

The distribution contains the six reading blocks, camera, glyph alphabet, spelling layer, visual pen, fonts, terminal and browser interfaces, and two example images. It leaves behind the optional example library and the training data. The Python environment, operating system, device drivers and libraries such as PyTorch are external in both size comparisons.

| Representation | Packed bytes with installer | Restored file bytes |
|:--|--:|--:|
| Lossless | 70,768,544 | 108,563,430 |
| Reading blocks and large pen matrices at reduced precision | 42,793,056 | 108,563,000 |
| Additional large projections at reduced precision | 41,308,649 | 108,563,000 |

The limit was 42,666,474 bytes. The second version missed by 126,582 bytes. The third was the first to fit. These are three representations of the same model. [Splitting floating-point data into byte lanes](https://arxiv.org/abs/2411.05239) exploits repeated bit patterns. Discarding low bits can change a response, so we made the choice using size alone and measured outputs separately.

The selected download is **1/103.29 of the size of** the specified 4,266,647,442-byte Qwen3-VL-2B-Instruct distribution as supplied. The baseline has its original precision and could also be compressed. After installation the ratio is 39.30. Neither number measures speed. The original learned size is unchanged. Installation took 158.23 seconds on one CPU, including reconstruction of the measured glyph table from the optical model. All 313 files and the rebuilt table were checked [offline](installed.json).

## Comparison on original pages

The [exposure screen](../evidence-geometry/exposure.json) selected 357 of 448 articles before printing. The initial grading check incorrectly expected all 448 in the printed set and stopped before scoring. The corrected check authenticates both lists, requires all 357 selected addresses for every reader and rejects any other response. We kept all questions and all previously recorded outputs. Each selected article has two questions, each printed in two typefaces, with the question erased in a second pass.

| Device | Same location, ink and spelling | Intact question | Erased question | Returned | Reading criterion |
|:--|--:|--:|--:|--:|:--|
| [CPU](cpu.json) | 2,839/2,856 | 1,420/1,428 | 1,419/1,428 | 2,856 | Pass at 99% |
| [RTX 4090 D](cuda.json) | 2,813/2,856 | 1,406/1,428 | 1,407/1,428 | 2,856 | Fail at 98.49% |

An accuracy loss is visible in English forum posts in sans. On GPU, correct spans fell from 162 to 159 of 256 questions. Correctly spelled answers fell from 148 to 145. Three fewer answers cost 1.17 percentage points, above the one-point limit. All four comparison groups per device retained their original cuts. The disagreement arose downstream of splitting the pictures. On CPU the same spelling comparison went from 147 to 148. Device comparisons use each device's own reference. The CPU runs both use [the same zero-width projection](deployment.md) for an unused statistic.

One CPU core spent 976.69 seconds in the original reading calls and 971.22 in the restored calls. The restored GPU version spent 15.18 seconds reading, with a median 3.50 ms per request and a 317,796,864-byte peak allocation. These clocks cover different execution paths. In the separate CPU pen check all 32 stops agreed, but only 31 of 32 free continuations retained the same action count and exact glyph stream.

**Keep the full-precision release.** The packed installation met the size target but missed both the device requirement and the writing check. Exact response parity failed on both devices. No answers were repaired. The focused page reader's parameter advantage is independent of this failed transfer test.

## Running an installed copy

The package and the test photographs stay on the workstation. The following commands exercise the local package from the repository root. The installer requires a fresh destination and the published digest. It rebuilds the visual vocabulary once. The [Book desk guide](../desk-kit/) also covers asking a question with a drawing and reusing an answer as input.

```bash
dir=.local/stream-v1/reader-storage
python research/reader_storage/unpack_reader.py "$dir/book.eqb" \
  --sha256 35a1dcf28ffb1fdca0a7c00ff5a67fe37ced561a1060e06caf2ac36d32be1a6d \
  --dest "$dir/installation"
python "$dir/installation" find --image "$dir/installation/examples/print.png" \
  --question "Who wore a coat?" --question "What color was the coat?" \
  --output reading
```

On the installation example the replies contained the pictured strings “The baker” and “red” at intervals [0, 9) and [17, 20). We checked the returned PNGs and their glyph packets. This is an interface check. The comparison above uses [questions on real articles](../evidence-geometry/documents.md).
