# Reading one picture from another

The model sees a drawing and one specimen of each of twenty unfamiliar characters. It returns the selected specimen, or an associated image supplied by the caller. Neither side needs a Unicode spelling. The 20 official Omniglot runs test that correspondence, with **398 of 400 correct** (95% run bootstrap interval 98.75% to 100%). The modified Hausdorff baseline gets 245. The paired advantage is 38.25 percentage points [31.00, 45.75].

[Sources](source-plan.md) · [Fitting rule](training-plan.md) · [Actual fits](fit.json) · [Page procedure](pages-plan.md) · [Freeze](freeze.json) · [Result](result.json) · [Reader](../../../radial/stream_atlas.py)

Two encoders trained for 8,192 updates each. The five development alphabets selected the smaller 264,864-parameter model and four views. Each view is a quarter-turn of the query and candidates in common. On the official test the single-view version got 394. The larger 1,056,064-parameter model got 392 with one view and 399 with four. We retained the development choice. All 800 challenge images had distinct recorded contents. None repeated an image in the learning and development material.

The dynamic output layer uses orthogonal coordinates to hold a fresh table. Here direct dot products and the projected field chose the same 400 answers. The [implementation](../../../radial/stream_atlas.py) preserves the identity and original pixels of an associated value. Extracting a meaning from that value is a separate task.

## Limits

* Removing the correct candidate produced four false acceptances. With it present, only 292 correct replies passed the same cutoff. The prespecified 80% requirement for accepted correct answers failed. Keep rejection optional.
* When the original drawings were laid out on artificial pages, the [learned separator](gaps.json) and matcher recovered 398/400 on spaced layouts and 387/400 on compact layouts. The comparison separator reached 395 in both conditions. These scores depend on the layout.
* The experiment supplies the candidates. Choosing among unrelated alphabets in one reference set can be easier than identifying a new recording within the same alphabet. [Within-script matching](../interleaved/) scored much lower. Neither result measures the ability to translate the writing.
