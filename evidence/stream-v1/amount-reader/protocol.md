# Can a visual reader return five different amounts from one receipt?

[Earlier receipt study](../linked-pages/) · [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98) · [Annotation format and attribution](https://github.com/clovaai/cord) · [Shared page memory](../open-sheet/protocol.md)

Our earlier answer-trained reader returned the two complete totals in both orders and both image arrangements on 59 of 100 test sets. A single photograph poses another problem. The total and the cash tendered can have identical digits at two different places. To check a reading one needs the particular piece of paper that supports it. Can a much smaller model find the relevant places, say when a field is missing and read the visible amounts?

## Data boundary and task

Use the 800 training, 100 validation and 100 test photographs from this edition of the Consolidated Receipt Dataset by Park and colleagues at NAVER, CC BY 4.0. We inspected training labels to define this experiment. The previous work used these photographs and total fields. The new comparison tests five readings, locations and costs. The photographs cannot serve as a fresh replication. Exposure of the pretrained comparison model is unknown. Use the original bytes. Preserve each official split and exclude from training any exact pixel match to either evaluation split. Keep validation and test labels sealed for this study until all photographed outputs and the one-page controls are frozen. Do not publish individual receipts, responses or field values.

Read the five rows in this order. These are fields of a single fixed form. The small reader always returns the entire form. It has no prompt template detector, external OCR, language backbone, stored examples or numerical balancing rule. Its outputs include the actual selected ink when it finds a field. Test a general language model with the corresponding five questions as well as a single request for all five.

| Field | CORD category |
| --- | --- |
| Subtotal | sub_total.subtotal_price |
| Tax | sub_total.tax_price |
| Total | total.total_price |
| Cash tendered | total.cashprice |
| Change | total.changeprice |

Use the original valid_line entries whose category is listed above. For each entry take the last signed numeric run in the non-key words in their published order. A run has optional + or − (ASCII), one or more ASCII digits, then zero or more groups consisting of a comma or period followed by digits. Do not convert prices, round, restore separators or include currency prefixes. Its location is the annotated word containing that run. Use the enclosing axis-aligned rectangle for the location score. A field with no entry is absent. If entries provide no numeric reading or conflict in their number, keep the field in the denominator as a failure. If more than one word supports the same labelled reading, any of those locations can support it. Publish the prevalence of such cases. Keep each role attached to an actual word even for repeated prices.

## A trainable visual architecture

A learned point detector finds candidate numbers and estimates the scale and inclination of the surrounding print. A second pass samples the image at the scale of those marks. Train a sequence reader to predict the marks joined by [connectionist temporal classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf). It can use training numbers from other roles and newly printed training strips. The output alphabet includes the digits, sign and separators. Preserve the original colour crop alongside a new glyph packet for the transcription. Return an explicit absence or a failed reading when appropriate. The crop is a proposed source for inspection. Its selection may be wrong.

Compare two fits with identical architecture, initialisation, data, steps, detector and transcription network. One permits independent selection by each field. The other fits a joint assignment in which a visible occurrence can have at most one role. Any number of fields can be absent. This restriction concerns locations, so a receipt can give the same amount twice. Use the exact sum over allocations for learning and the highest scoring allocation for joint output. Also apply joint selection to the independently trained scores. This last comparison separates the effect of changing the decision from the effect of changing the learning rule. Report the fraction of evaluations where the unrestricted winner would reuse an occurrence. Identical proposals in distinct slots can still overlap in the source. Do not represent this constraint as a guarantee of disjoint pixels.

The [point detector](https://arxiv.org/abs/1904.07850), [joint reading and extraction](https://arxiv.org/abs/2005.13118), [image-to-record generation](https://arxiv.org/abs/2111.15664) and [probabilistic assignment](https://arxiv.org/abs/1209.6299) all have precedents. Our question concerns the trade between joint visual assignment, a returned witness and the cost of a small separate reader on these five fields. The biological motivation is [centre and surround contrast](https://pubmed.ncbi.nlm.nih.gov/30188320/). Give the reader local contrast and absolute brightness. The assignment law uses the finite [partition sum over binding states](https://link.springer.com/article/10.1007/s10910-013-0287-8) from statistical thermodynamics. A field is either vacant or bound to one site. Its statistical weight is learned. We make no claim that the brain implements this algorithm.

## General reader

Use the original Qwen3-VL-8B-Instruct with our ordinary glyph output and feedback. Give it the same complete RGB photographs. First use one request for all five fields, then five independent questions sharing the high-resolution page prefix. Use the largest uniform view of up to 2,560 visual positions. The one-request comparison can spend up to 96 actions. The individual questions use the existing short-answer limit of 64. Require natural completion and a readable message. Accept surrounding whitespace. For the combined reading split on line endings, with exactly five nonempty lines required. For both readings an absent field is a single ASCII question mark. Do not repair the outputs. Retain the frequency of format errors separately. Use these requests verbatim.

```
Read these five amounts from the receipt in order: subtotal before tax, tax amount, grand total, cash tendered, change given back. Write one amount per line. Use the printed digits with their punctuation and sign, without currency symbols. Write ? alone for a missing field. Return exactly five lines and no other words.
```

For each of “subtotal before tax”, “tax amount”, “grand total”, “cash tendered” and “change given back” replace FIELD below.

```
What is the FIELD on the receipt? Return the printed number with punctuation and sign, without currency symbols. If it is missing write ? alone.
```

## Scoring and decision

Score the five answers on each photograph. The primary statistic is the fraction of exactly correct fields including absences. Also require an exact match on the stratum of present fields for any parity claim. Report absence precision and recall, exact signed digits after deleting just commas and periods, all five fields correct, results by field and exact readings with a location overlap of at least 0.5 intersection over union. No valid-location credit for absence. Give the corresponding chance to locate the correct word among all candidates. For the compact reader expose and test the actual selected images and the glyph packets. Count the cost of finding all candidate positions.

For each split resample photographs in original order with PCG64 seed 1200429 and 10,000 paired bootstrap draws. Group equal RGB images if present. Report 95% percentile intervals. Require a positive lower limit for joint minus independent on field accuracy in both splits for a gain from the combined intervention. Require the same against joint decoding of independent scores to attribute the gain to training. For a useful equal-quality speed comparison require lower limits above −0.02 on all and present fields against **both** general readings in both splits. If this fails publish the quality loss, keeping the small model experimental. A claim of a hundredfold speed advantage additionally requires the paired lower bound of the total elapsed-time ratio to exceed 100 against both general readings on both splits. Include image decoding, the original question setup or fixed form, the model passes and construction of all answer packets in warm single-image time. Synchronise the device. Exclude reading bytes from disk, weight loading and writing audit files. Report loading, model sizes, peak memory and power-counter intervals separately. Neither a parameter ratio nor a result on this extraction task establishes a general language speedup.

Use one 4090 D for each accelerator phase, up to 94% of the CUDA allocator, one CPU core, at most 20 GiB host memory and zero swap. No overlapping fits. Use at most eight hours a phase and two hours at up to 8 GiB for CPU work. Freeze the numerical schedule, training inputs and comparison code before the fit. Only training data may inform optimisation. Preserve terminal weights, raw predictions, missing outputs, stop events and receipts. No automatic change to the default language model.
