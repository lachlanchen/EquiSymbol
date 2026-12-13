# An external test of traditional Chinese handwriting

The [test conversion](https://huggingface.co/datasets/AlienKevin/STUSTEECS_Chinese_MNIST/tree/e844da9b320285a407ea06cc0f42f03bba31c404)
of the [STUST EECS release](https://scidm.nchc.org.tw/dataset/stusteecs_chinese_mnist)
contains **55,531** images. The primary set contains **55,514** images,
13,063 distinct labels and just **six writer IDs**. The number of
characters is much larger than the number of recorded hands. Nothing
establishes that the IDs are independent writers or that their writing
represents other populations.

Each image is a grayscale PNG of 96 by 96 pixels. Eight rows lacked
a single-character label. Six more were blank. Three had a mask with
different labels. No primary outline matched any of the 488,508 earlier
training outlines or 9,055 development outlines under the specified
32-pixel thresholded comparison. Four primary labels were outside the
trained vocabulary and remain in the denominator. Distinct masks can
still be drawings of the same character.

Pillow and OpenCV agreed on all pixels. There were 55,526 distinct
grayscale arrays. [A second pass](verify.json) started from the
Parquet columns and checked the addresses, normalized pixels, masks and
attrition. Side-by-side inspection of the twelve predetermined original
images and normalized views found the correct orientation and dark ink
in all twelve. Fine diagonals become lighter on reduction to 48 pixels.
No model outputs entered this inventory.

[Source rules](sources.md) · [Source hashes](archive.json) ·
[Primary counts](inventory.json) · [Inventory program](../../../../../research/stream_stust.py) ·
[Recount](../../../../../research/check_stream_stust.py)

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.
本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。
Use is limited to noncommercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
The original material and derived image records are private.
