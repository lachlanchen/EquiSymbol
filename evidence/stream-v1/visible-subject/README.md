# Show the history of the character that was asked for

[Try the local model](../local-illustrations/usage.md) · [Subject experiment](protocol.md) · [Model size experiment](../local-illustrations/protocol.md) · [Results](result.json) · [Additional controls](../local-illustrations/result.json)

An illustrated dictionary with no entry for 水 once showed three drawings of a different character. Restricting the search to a list of illustrated headings guarantees an error when the subject has no page. We trained a small network to find the character in the question first. The reader can now report a name that the book lacks.

On 512 requests for absent entries, the earlier point model identified the correct missing subject on 419, and returned illustrations for a different character on 74. The new network with fallback identified 335 and showed wrong drawings on 123. We cannot recommend replacing the earlier pointer with this fit.

## One change in a printed question

Each of 16,384 training pairs differed at the subject. We subtracted the pictures, squared the difference and computed its centre. Each member of the pair alone was a training image. The network learned to predict that centre without a transcript or an illustration. The signal depends on knowing which character to change. [The identity](proof.json) requires a change that can be seen. Matching the layout keeps other changes out of the target.

First English pair and its squared change | First Chinese pair and its squared change
--- | ---
![English A](teaching/en-0.png) | ![Chinese A](teaching/zh-0.png)
![English B](teaching/en-1.png) | ![Chinese B](teaching/zh-1.png)
![Changed pixels](teaching/en-response.png) | ![Changed pixels](teaching/zh-response.png)

The fit used 16,203 different subjects. We excluded the evaluation subjects in the varied role. 11 excluded characters also occurred as ordinary text. A [missing space](spacing.json) joined English words on 3,524 training pairs and ran the preceding word into the subject on 525. We show the original pictures. The [corrected generator](../../../research/visible_subject/sentence_frames.py) is available for future training. The 32 English evaluation prompts used separate wording. The effect of the missing space on the fitted model is unknown.

The [model](../../../models/glyph-stream/visible-subject/point.safetensors) learned 749,355 parameters over 393,216 presentations in 120.8 seconds on one RTX 4090 D. That is the time for the small network after creating the pairs. The general reader was already trained. The optical search compares the selected image to 88,447 printable characters. It can refuse a poor match or two indistinguishable shapes.

## Four requests per character

We paired an illustrated entry with an unavailable heading 128 times. Both were requested in each direction in English and Chinese. Available counts correct headings, then complete replies with every original drawing in the requested order and a stop. Missing counts recognised names, correctly named refusals and errors that returned any illustration. A perfect pair requires all eight replies. A reader that always refuses cannot succeed.

Reader | Available name | Complete | Missing name | Named refusal | False illustration | Perfect pair
---|---:|---:|---:|---:|---:|---:
Closed | 348 | 303 | 0 | 0 | 512 | 0
Joint | 340 | 275 | 335 | 335 | 123 | 20
Open | 339 | 296 | 107 | 107 | 214 | 7
Point | 336 | 271 | 329 | 329 | 122 | 19
Previous | 418 | 353 | 419 | 419 | 74 | 47
Deferred | 340 | 275 | 335 | 335 | 123 | 20
Local | 336 | 213 | 329 | 329 | 122 | 2

Each of the first five columns has 512 trials. The last has 128. Even a single correct series does not establish an unbroken historical lineage. The right answer here consists of the edition's selected examples and its order.

**Closed** searches within the book inventory. **Open** expands the search vocabulary. **Point** reads only from the new location. **Joint** tries Point first, then accepts an Open answer with a verified visual match if Point declines. **Previous** uses the earlier, coordinate-supervised network with the same fallback. All five use the same 8B model for reading direction. **Deferred** can avoid that step if a missing entry is already identified. **Local** uses a small direction reader and has no spelling fallback. All read the printed captions.

Reader | Complete English | Refusal English | Complete Chinese | Refusal Chinese
---|---:|---:|---:|---:
Closed | 149 | 0 | 154 | 0
Joint | 205 | 247 | 70 | 88
Open | 146 | 59 | 150 | 48
Point | 201 | 242 | 70 | 87
Previous | 205 | 252 | 148 | 167
Deferred | 205 | 247 | 70 | 88
Local | 167 | 242 | 46 | 87

Each language column has 256 requests. Refusal requires the correct name. The readers used exactly the same printed requests in each comparison. These are newly assembled questions about the same type of material studied earlier. The underlying pretraining corpus is unknown.

## Uncertainty about entries and wording

The following differences are Joint minus the indicated control in percentage points. We made 10,000 paired draws with replacement, first of subject pairs and separately of the 16 groups of questions. The two intervals describe different sources of uncertainty. Neither covers the variation between training runs.

Contrast | Resample subjects | Resample wording
---|---:|---:
Complete versus Closed | -5.47 [-11.52, +0.78] | -5.47 [-14.84, +4.30]
Complete versus Open | -4.10 [-10.35, +2.34] | -4.10 [-13.87, +6.06]
Complete versus Point | +0.78 [+0.20, +1.56] | +0.78 [0.00, +1.76]
Complete versus Previous | -15.23 [-19.92, -10.74] | -15.23 [-27.34, -3.52]
Perfect versus Previous | -21.09 [-28.91, -13.28] | -21.09 [-40.63, -4.69]
False illustrations versus Closed | -75.98 [-80.08, -71.88] | -75.98 [-87.30, -64.84]
Correct refusals versus Point | +1.17 [+0.20, +2.34] | +1.17 [+0.20, +2.54]

Joint lost 30 perfect pairs against Previous and gained three. The largest change was in Chinese. Joint read 88 of 256 available headings, compared with 166 for Previous. Both read 252 in English. Removing an available entry after locating the subject suppressed 340 Joint answers. It preserved 125 replies about the wrong entry and caused zero new substitutions.

## How much can run on a CPU?

The [local reader](../local-illustrations/) requires an explicit task and an edition. It uses 5,746,046 learned parameters. Joint uses 8,772,019,523. The ratio is 1526.6×. Counting the common optical prior changes that ratio to 1397.5×. Neither ratio includes the physical book or the font inventory. Both are needed for this task.

On complete available answers Local minus Joint scored -12.11 points [-16.80, -7.42]. On named refusals the difference was -1.17 points [-2.34, -0.20]. Local missed the registered quality requirements in spite of its size advantage. Deferred produced the same visible replies as Joint on all 1,024 trials and needed the language model on 609. The two readers still require the same weights.

Reader | Total seconds | Median ms | 95th percentile ms | Speed ratio | 95% interval
---|---:|---:|---:|---:|---:
Joint | 31.91 | 228.05 | 361.83 | 1.00 | 1.00 to 1.00
Deferred | 26.25 | 197.37 | 342.91 | 1.22 | 1.11 to 1.35
Local | 19.57 | 140.39 | 240.63 | 1.63 | 1.51 to 1.78

These are matched timings for the first 128 requests in source order, with 59 direction computations skipped by Deferred. The ratios divide the total time for Joint by each total. The intervals resample the represented pairs. Local used one processor thread. The other readers used a 24 GB RTX 4090 D and one processor thread. The ratios compare those deployments. The full book was already available. There were 88 subject pairs represented among the 128 timed requests. The number and cost of avoided calls depend on the mix of present and missing entries. These times exclude loading the model and building the optical index.

[All source counts](sources.json) · [Closed public records](verified.json) · [Recount](recount.json) · [Second recount](../local-illustrations/recount.json) · [Experimental limits](../local-illustrations/protocol.md)
