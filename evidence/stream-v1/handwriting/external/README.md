# When a drawing outlives its reading

On 560 isolated drawings from [JieZi](https://huggingface.co/datasets/Ran0/JieZi/tree/af8833b93a46a87a0360e88caf5df45e7c2dc7fc), the camera returned the catalogue character 180 times (32.1%). A separate pass carrying each whole picture through the model's local alphabet and a framed PNG preserved all 560 at the original dimensions, down to each RGBA byte. Image transport remains useful when the model cannot name the mark. None of the seven scripts met the [advance requirement](plan.md) for reliable recognition.

| Publisher script | In character bank | Camera exact (95% Wilson interval) | Exact via sign route / admitted | Right script via sign route | Ungated character, first / top 5 |
|---|---:|---:|---:|---:|---:|
| Oracle | 71 | 39 (38.1–59.5%) | 39/78 | 73 | 39 / 47 |
| Bronze | 73 | 28 (25.5–45.9%) | 28/75 | 44 | 28 / 42 |
| Warring States | 70 | 22 (18.9–38.1%) | 21/66 | 19 | 21 / 31 |
| Seal | 55 | 23 (20.0–39.5%) | 21/39 | 32 | 25 / 30 |
| Clerical | 58 | 30 (27.7–48.5%) | 6/27 | 22 | 15 / 20 |
| Regular | 70 | 34 (32.3–53.4%) | 6/21 | — | 21 / 30 |
| Cursive | 54 | 4 (2.0–12.2%) | 0/43 | — | 0 / 2 |

Each row contains 80 different heads. The rows together represent 540 heads. Exact means the entire projected reading equals the catalogue character, with no simplification, variant conversion or space removal. Some historical readings are contested. Stage accuracy uses the five script names with a direct counterpart. Among those 400, the full camera returned the expected script on 190 and the isolated network's top category agreed on 250. The latter bypasses thresholds. The other two scripts have no dedicated class.

The ordinary [assistant](../../assistant/) first tests whether the image is a single historical sign. That route supplied 121 correct heads on 349 admissions and included 152 correct heads within its five candidates. The page reader supplied the other 59 hits, including nine whose labels were absent from the sign bank. A separate [veto for uncertain readings](../../heritage/selective/) left 135 exact character outputs overall. Abstentions retain the source. The alternative reading can be studied without overwriting the drawing. Confidence learned on other collections does not establish a reliable historical attribution here.

## Audit

The [selection](selection.json) uses only files linked to both relevant questions. The source inventory includes 336 content digests with conflicting head labels. None had an address in this two-task intersection. Six candidate files had a multicodepoint spelling in a single-character directory. These account for 54 source records across tasks. The [originals](originals.json) comprise 2,119,459 bytes in 463 image dimensions. Visual inspection of two per script found isolated dark forms on light backgrounds, including a visibly blurred regular-script example. During contact sheet assembly one local download was inadvertently overwritten. It was restored from the publisher. All 560 files were verified against the original Git LFS hashes before inference, made read-only, and checked again in the independent replay. The [dataset card](https://huggingface.co/datasets/Ran0/JieZi/blob/af8833b93a46a87a0360e88caf5df45e7c2dc7fc/README.md) specifies CC BY-NC-ND 4.0. The study is evaluation only. No dataset images, example answers, modified reproductions or individual addresses are distributed.

The [frozen readings](freeze.json) precede [scoring](result.json). The ordinary camera took 15.37 seconds in total on one CPU core, with median 15.01 ms per image. All 560 original inputs remained attached to the camera result. The separate transport test explicitly supplied the whole image as an anonymous glyph, so its success says nothing about segmentation of larger pages. The [independent audit](verification.json) compared every normalized binary outline against 249,524 training outlines using integer exclusive-or and population count. The closest differed at 38 of 1,024 bits. No drawing fell within the eight-bit exclusion radius. Other kinds of dependence, including similar drawings from a shared historical source, remain possible.

[Original selection and fetch](../../../../research/prepare_stream_seven_scripts.py) · [Camera and assessment](../../../../research/check_stream_seven_scripts.py) · [Independent recount](../../../../research/verify_stream_seven_scripts.py)
