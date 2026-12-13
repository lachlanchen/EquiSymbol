# Can a small reader learn where a visual teacher sees a resemblance?

The [earlier character reader](../transfer/reading/) missed over half
the original Bei and Tie labels. The packet carries an original picture and a learned
hypothesis. Modern handwriting
is distinct from printed type, and a closed alphabet of one reading
per class cannot describe a previously uncoded sign. Keep the physical
record intact through every comparison.

## Three matched continuations

Keep the original [128-coordinate nested checkpoint](../character/selection.json)
as a fourth, unchanged control. Restore it independently for each fit.
The frozen 24,956-row vocabulary, classifier geometry, architecture and
source detector are unchanged. The fits see identical character labels,
positions, batch lengths and transformation draws. No external reading
or language model label enters the targets.

1. **Repeat.** Rehearse the original training shapes. For each proposed
   [additional drawing](material.md), sample a recording of the **same**
   character from the original training collection.
2. **Faces.** Replace just those recordings by original glyphs from the
   added faces. Supervise writing style only on the common input slots.
3. **Vision.** Use the identical data as Faces. On each batch also transfer
   similarities between glyphs from a frozen
   [Qwen3-VL-2B visual encoder](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203).
   No questions, prompts, context or answers go to the teacher. It
   processes each training shape independently. Its training history
   may overlap with benchmarks. No teacher weights enter the student.

All arms use seed 841035, 32,768 steps and a fresh fused AdamW optimizer.
Learning rate rises to 0.00075 over 512 steps and decays by cosine to 4%.
Weight decay 0.025, betas (0.9, 0.96), gradient norm limit four. BF16
convolution with FP32 master parameters. Use the terminal checkpoint and
record the complete draw order, image and label digests, initialization,
periodic losses, peak memory and time. Interruptions may resume at a
verified checkpoint with matching optimizer and random state.

Draw 128 historical, 64 handwritten, 48 brush, 32 manuscript and 64
ordinary print images in shuffled cycles per source. Add 48 images from
the old collection with probability per recording proportional to the
inverse square root of its label frequency, then 64 additions or their
matched controls in shuffled cycles. Include 64 mixtures of two or four
recordings for the existing group detector. Use the original jitter,
the mean of three normalized cross entropies over prefixes of widths
32, 64 and 128, and 0.25 times the source loss.

## What the teacher contributes

Use one 64-pixel grayscale image with 16 patches per cell. Disable
cross-cell attention. Match the native processor and four final merged
vectors in an independent batch and after reversing input order before
producing the bank. Require a cosine of at least 0.999 against the
reference on the first 32 glyphs. Average the four merged vectors of each
image. Combine unit vectors from the final layer and the last preceding
deep visual layer with equal weight. Center on the training mean and
normalize. Keep a fixed signed Gaussian projection to 768 coordinates,
renormalized, in half precision. Preserve a numerical record of the
distortion on the first 512. Select no layer or example by class accuracy.

For the 448 single recordings of each step, form two cosine matrices
using the teacher on the original picture and the student on the
distorted picture. Remove the diagonal. Minimize the mean row-wise
KL divergence from the teacher's softmax at temperature 0.10 to the
student's at 0.10 with coefficient 0.35. Only Vision has this term.
Use full-width features. This follows the idea of
[similarity transfer](https://openaccess.thecvf.com/content_ICCV_2019/papers/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.pdf).
We use distributions of relations and keep the existing supervised loss.
Record the time, teacher parameters and temporary storage separately.

## Which model can be offered as an optional reading?

Use the same 2,292 NCCU drawings and 6,763 Long Cang type specimens
as in the [earlier calibration](../character/calibration.md). Include
the original 13,707 historical development shapes. Record exact matches
on each collection including unavailable readings. Keep the first choice
and acceptance separate. A deployable challenger must be within 1.5
percentage points of the unchanged parent in each of these three groups.
Calibrate acceptance on the first two by the existing rule (first whole
percent giving at least 20% coverage and 90% precision on both).
Require no more than 2 additional percentage points of false singleton
decisions relative to the parent on 1,024 artificial groups of
development recordings under seed 841036. Choose the eligible model
with the highest mean of the three group accuracies, ties in order
parent, Repeat, Faces, Vision. Otherwise keep the parent. Do this before
examining any external classification. Every reading remains optional.
A [separate small-table test](dictionary.md) may compress the selected
reader only under its stated conditions.

## Evaluation held apart from model selection

Freeze predictions for **every** arm before joining any evaluation labels.
Use original verified input pixels. Measure unrestricted first choice,
top five, acceptance and hits among accepted images. Empty or invalid
inputs never give a correct reading. Exact Unicode only. Keep original
RGBA dimensions and bytes available. Compare with exchanging each input
for the next different mask in its own file, without screening the label.
Report material overlap with all training images by normalized shape.
Exclude any newly found matches in the clean analysis and report the
original inventory in full. No information from that screen may change
any fit. Include the full historical test as an earlier regression panel.
Separate ink-only transcription from use of the historical library.

* Primary transfer is the effect of Faces minus Repeat and Vision
  minus Faces on the [previously unused STUST set](stust/inventory.md).
  Report both contrasts separately. Require the lower endpoint of the
  paired 95% interval above zero under both writer ID and character
  resampling for each effect. Use 10,000 PCG64(841037) whole-cluster
  resamples with replacement, pooling all observations in selected
  clusters. Report signed gains and losses and the individual margins
  across all six writer IDs. These are fixed-model, marginal intervals
  with few writers and no adjustment across methods.
* Repeat this comparison on the earlier Bei and Tie sets as a diagnostic.
  Test the selected model against the previous reader and the exchanged
  input. Report every adverse result. If a claim of broad improvement
  fails on either set, restrict it to the demonstrated domains. Never
  select weights or enable automatic transcription based on these tests.
  Retain individual cases privately under the source terms.

Use a single owner on one RTX 4090 D, at most 18 GiB device allocation,
two CPU cores, 16 GiB host RAM and zero swap. Allow two hours for visual
feature extraction and 90 minutes per fit, plus one hour for calibration
and one hour per held evaluation. CPU checks use one core, 6 GiB RAM,
no swap and up to two hours per phase. No updates on held data.
