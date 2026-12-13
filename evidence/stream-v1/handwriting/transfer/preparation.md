# A transfer test on inscriptions and works of calligraphy

The [source plan](sources.md) reserves the two public HCSU collections. The originals and annotations remain local. This preparation makes no predictions and cannot establish accuracy.

Collection | Images | Eligible | Different labels | Hands | Distinct filenames | Positions matching the metadata order
---|---:|---:|---:|---:|---:|---:
Bei | 3,240 | 3,235 | 1,755 | 36 | 1,984 | 5
Tie | 3,780 | 3,779 | 2,056 | 42 | 2,167 | 0

Names repeat under different hands. The [loader](../../../../research/prepare_stream_calligraphy.py) checks each archive member against the pair of hand and filename and requires the mapping to exhaust both lists. All 7,020 original images have distinct normalized outlines. No outline matches one of the 249,524 historical training outlines. Neither the file bytes nor a normalized handwriting mask matches any of the 19,827 admitted handwriting training images. These checks cannot exclude another reproduction of the same work. The metadata provide no common volume or page identifier. Twenty-nine hands occur in both collections.

The eligible subset excludes five images marked missing and one label outside the single character criterion. It retains blurred images and one image with no quality tag. All 7,020 remain in the complete denominator. The first two images of each script in each collection gave 20 upright, dark-on-light single-character crops with varying density. Several have strokes close to a border. The private contact sheet was made from archive pixels, with only size and spacing changed for inspection.

The [independent check](../../../../research/check_stream_calligraphy_sources.py) compared every annotation, decoded image and eligibility flag again, using the original training records for outline identities. See [inventory](preparation.json) and [replay](verification.json).

Source credit goes to Yao, Liu and Ye, [*HCSU: A Dataset and Benchmark for Fine-Grained Historical Calligraphy Style Understanding*](https://doi.org/10.1007/978-3-032-37461-5_5), ECCV 2026. The [pinned data](https://huggingface.co/datasets/Tongji209/HCSU/tree/77b5185a2b1405beea27ba1bc424b06787241bd8) are supplied under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The data and transforms are reserved here for noncommercial research evaluation.
