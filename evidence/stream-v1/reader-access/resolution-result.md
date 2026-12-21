# Keeping the original lettering of a large scan

[Try it](../../../READING.md) · [Study design](resolution.md) · [Implementation](../../../research/reader_access/resolution.py) · [Checks](resolution.json) · [Per-image records](resolution.jsonl.gz)

The reader can open a single scan larger than the line camera accepts. It takes the same samples that the language model would use on the whole page. Each proposed mark has a second location in the original image. During that turn, `answer.take(start, stop, field="page-source")` returns those original pixels. Editing the page drops the old link. Retain the original file if you will need those locations again.

We checked all 84 images over the camera limit in the 626-image training part of SROIE and one ordinary control. Each was presented both as a question and as a page. On all 170 presentations the model grid and all 574,758,912 scalar samples agreed bit for bit with the direct whole-image treatment.

| Role of large scan | Scans with several marks | Proposed regions | Reopened endpoint marks |
|---|---:|---:|---:|
| Source page | 84/84 | 51,714 | 168 |
| Pictured question | 84/84 | 25,192 | 168 |

All 76,906 returned regions matched direct crops in the original oriented image in shape and every pixel. The first and last mark on every large input also survived export and reimport. A box can cover several characters, part of a character or non-text ink. This check establishes access to the pixels. It does not measure reading accuracy. An independent task with a held scan must test the answer itself.

The CPU check took 362.7 seconds on one core, including preparation, comparison and byte verification, with a peak of 2.46 GiB in the service and zero swap. A [separate preliminary run](../reading-speed/trial.json) shared the language processor's GPU for the line network on six training questions and a large scan. The proposed cuts, crops and readings matched on all seven, with small confidence differences. The full camera comparison uses other images.
