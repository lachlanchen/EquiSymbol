# Read the user's pictures with the same 19.29M weights

A scan reader learns to look up a printed value on a mostly English office page. Does this carry over to a camera photo, a movie poster or an application screen? The experiment uses the questions and uncut pictures selected for the [local application](../observed-pages/protocol.md) on OCRBench v2. Fix this comparison before fitting Page and before any application predictions on these pictures. These are public tasks. Past exposure by pretrained components is unknown.

## Model and observations

Use the [Page model](../page-memory/protocol.md), with both memories open, independently of its other scores. No switching to Local, companion model, ground truth OCR, threshold tuning, choice of answer type, manual crop or retries for bad answers. The learned camera sees the original picture and chooses its own route. For each request take one typed question as released. Use the normal page opening, asking, glyph export and spelling code of the command. Preserve both the selected marks and the model's interpretation. Keep tokens and the balanced symbol representation where the whole reply has a spelling.

Use [the original 160 addresses](../observed-pages/reserve.json) and the same within-collection displacement, 320 attempts in all. Captured Doc, movie_poster and RICO constitute the 96-question English comparison. The 64 Chinese document questions probe a boundary because the scan spelling alphabet was trained for English. Keep these visible and separate. Store every response privately. Confirm the original frames, question and page hashes, stop, pixels, complete spellings, projected codes and locations before scoring. Count expected input or length rejections as failures. Abort on a program error and keep the original attempt.

## Scoring

Use the earlier normalization and complete-stop requirement for an exact match. Give zero to an unresolved spelling. Also report normalized edit similarity. Take 10,000 paired circular two-question block resamples per collection, stratified for English, using the same seed as the earlier evaluation. The primary comparison is the change in exact English replies from the existing native extractor to Page. Separately compare Page with displacement, the guided and the whole-picture responses. Show counts per collection, exposure to each camera, elapsed time including preparation and export of the marks, and omissions. The installed service and the local Python call have different transport and file costs. They cannot establish a speed ratio.

Require a positive 95% lower limit for exact English answers against both the earlier extractor and the displaced condition, plus the original Page adoption criteria, before recommending a change in the application. Otherwise retain the current choices. Check the first original entry of each collection through a new process and independently inspect the first successful export and first rejection if present. Treat a picture or transcription disagreement on the same device as a failed integration check. The artwork, originals, answers and questions stay private.

One process at a time, one CPU, no process swap. Permit at most one RTX 4090 D with 19 GiB allocated memory, 16 GiB host RAM, 45 minutes per phase and 6 GiB additional storage. A fresh invocation may use the CPU for a separate unpaired portability check.

[Fu et al., OCRBench v2](https://arxiv.org/abs/2501.00321) · [Source files](https://huggingface.co/datasets/ling99/OCRBench_v2/tree/c7e7cdf23bdb6774661e9b0caf0d9935a42feb8b)
