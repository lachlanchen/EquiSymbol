# Finding individual letters before reading them

The [current camera](../routing/camera.json) proposes cells using a
network taught on artificial pages. On actual books even the best
[column reading](../README.md) made four edits per ten characters.
Preserving a crop says little about the strokes the camera left out.
The [new inventory](verification.json) provides localized letters
in independent books. Test whether a short continuation on their
real images improves the ordered visual stream.

## Single change

Retain the original 106,917-parameter detector, centre-vote loss,
grouping into columns, source rectangles, post-processing and
independent font reader. Fine-tune only the detector. Do not consult
character names, alternatives, line transcriptions or answers.
Use the [source terms and partitions](material.md), the [inventory](inventory.json)
and [current camera](../routing/camera.json), respectively

* `ba0f60392a4ddda0e6e509601a3eda148f4f4cb854e97a7d369342e2689805e4`
* `746118d973a8a3cabb2ab8392ce896ae650dbad5b1b39834ec2885e1c33e2366`.

Train on the 25,082 annotated locations of 197 pages in eight groups.
Per step draw 16 views on the original 160-pixel training grid. Draw
12 from real images and 4 from a fixed bank of 4,096 fresh synthetic
views of the original kind, independently of the photographed cases.
Select a real page with equal probability between sampling uniformly
by work and by page. Anchor 80% of real crops on a random box with
jitter and the rest at a random location. Vary scale, ink, noise
and angle. To avoid truncating a large proportion of letters at the
edge of a fragment, supervise only its inner 128 pixels for the real
part, retaining visible contributions of centres outside that region.
Use seed 841301, AdamW, 0.0004 peak, 128-step warmup, cosine decay
to 5%, 0.01 weight decay, norm clipping at 2, 6,144 updates. Save
the half and terminal checkpoints. Retain both. Stop on a nonfinite
loss. Do not resume from the better-looking intermediate loss.

## Calibration and controls

Expose development coordinates for all 25 pages from two other
groups. Compare the published camera with no tuning, the same
detector calibrated on these pages, and the adapted detector with
the same calibration. Use the page as supplied, no manual crops.
For the vertical reader compare the actual boxes before the wider
multi-layout camera veto, in all conditions. Retain the support
and density checks, including their possible empty output. Calibrate
scale in {768, 1024, 1280, 1408, 1664}, confidence in
{0.40, 0.50, 0.60, 0.70, 0.77, 0.83} and expansion in
{0.92, 1, 1.08}, maximizing mean ordered F1 across groups.
Break ties by smaller scale, larger cutoff, closeness of expansion to
one, smaller expansion, earlier update. Use the original published
font comparison on the resulting boxes in every arm. Cross the chosen
geometry with the original weights, and score adapted weights at
the old production settings too. This separates learning from a
change in resolution and threshold.

## Measurement

Read all 112 remaining pages of four held-out Hán-Nôm groups
and the last 48 pages of 24 reserved works of
[AncientDoc](https://aclanthology.org/2026.findings-acl.1438/)
in [original roster order](../roster.json) (reserve offsets 48–95).
Check decoded full-image duplicates and near copies against training
before fitting. Use grayscale area-resized 32 by 32, average absolute
difference at most 1.5 on 0–255 values as the near-duplicate screen.
If any held or development page matches training, exclude its entire
training group for this fit and report that change. Do not train on
AncientDoc. If an original cannot be retrieved, leave its panel pending.
Seal all warm predictions including raw boxes, reading order, crops
by content hash and the optional symbol hypotheses before joining
test coordinates and transcripts. Do not look at the questions or use
any model's response to select a detector.

For integer half-open rectangles, define a valid match by intersection
over union at least 0.5. Report maximum cardinality one-to-one matches
and, separately, maximum matches respecting **both** orders. Use
publisher character order including uncertain, compound and unassigned
labels. For the latter metric use a longest increasing chain on all
eligible pairs, not the order of a single spatial assignment.
Primary F1 is twice that chain length over the sum of predictions and
labels, pooled within each book, then averaged over books. Include
recall, precision, empty readings, the order penalty, and breakouts
for uncertain and supplementary characters. Verify original RGBA
for every returned picture through intermediate storage. Compare
physical order independently of text. Score secondary character error
by NFKC followed by removal of whitespace, retaining all remaining
characters. Use concatenated per-box text in published order for
Hán-Nôm and the publisher transcript for AncientDoc. Report normalized
edit counts and changes by book. Report representability in the
optical alphabet, without dropping out-of-alphabet targets.

Report paired 95% percentile intervals over books (10,000 PCG64 draws,
seed 841302). Four groups give descriptive evidence only. To offer
an optional manuscript view require exact transport and mean ordered
F1 at least 0.80, above both the deployed and calibrated controls by
at least 0.02 and improved on at least three of four books against
each. To recommend the change on ordinary vertical pages also require
a lower confidence limit above zero for the drop in character error
against the deployed detector on the independent AncientDoc works.
Otherwise keep that reader. Do not change the horizontal or mixed
page default on this evidence. No claim of language understanding.

Use one 4090 D, up to 16 GiB allocated, two CPU cores, 12 GiB host
memory, no swap and 90 minutes per training or emission phase.
CPU-only phases use one core, at most 6 GiB, zero swap and 90
minutes each. Retain all results, including failures.
