# New illustrated paragraphs for the print comparison

Use these six digital works from the [Kent mirror of Project Gutenberg](https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/), in numerical order. Screening looked at markup, source image dimensions and contrast. Books that contribute no small pictures remain in the source inventory. A book must contribute a positive paragraph to count towards eligibility.

* [Stories of Useful Inventions](https://www.gutenberg.org/ebooks/41219)
* [The Story of the Alphabet](https://www.gutenberg.org/ebooks/46388)
* [Drawing for Printers](https://www.gutenberg.org/ebooks/53561)
* [Picture-Writing of the American Indians](https://www.gutenberg.org/ebooks/54653)
* [The American Printer](https://www.gutenberg.org/ebooks/56817)
* [Egyptian Decorative Art](https://www.gutenberg.org/ebooks/70049)

Use the [unchanged sampling code](../../../../research/stream_print_material.py) from the earlier six-book comparison. Keep all paragraphs containing an illustration of the original size and proportions, and the paired ordinary text matched within each work. A picture means an actual image element, including print variants, symbols and ornaments. Store the publisher pixels, wording and placements privately. Use the normal 32-column Liberation Serif rendering at 32 pixels per em as the only primary result. Also render the identical paragraphs with DejaVu Sans at 25 columns and binarize the primary pages at 180 as secondary checks. A completely invisible insertion in a secondary rendering is an absence of measurable ink. Report it and retain that page. Verify all underlying HTML and illustration hashes and retain all previously unsuccessful conditions on the older sets.

Use the published detector and second verifier at their own previous operating points. For the new verifier, [calibrate](plan.md) once on the original Chinese development layouts and 64 generated layouts per script (32 positives and 32 negatives, alternating in Chinese and English separately), with the training compositor, separate fragment offsets and seed 911213. Do not use test labels for pruning candidates. Freeze all three new views and both earlier cohorts before scoring. For exchanges move to the next other work in original order within each condition and polarity, wrapping around, checking for shared images. Use the common decision rules of the [study](plan.md). Count every extra box. Resample whole books in numeric order. No new classifier scores or development results were inspected when choosing these works. Use one CPU core per stage, no GPU, up to 5 GiB and zero swap. Allow up to 90 minutes each for preparing, emitting and scoring.
