# Carrying an unfinished character between models

An individual symbol can end inside a character. This happened for 504 ordinary entries in the compact alphabet and 1,448 in the local Qwen alphabet. A reader that decodes every symbol separately with replacement loses those bytes. Here a mark with two grey rails holds each incomplete byte until its neighbours arrive. A black frame encloses an internal control. A genuine photograph without a byte spelling stays available as an [image](../../../radial/stream_folio.py).

| Vocabulary | Whole UTF-8 | Includes fragments | Internal controls | Actions recovered from RGBA | Also checked through PNG |
|---|---:|---:|---:|---:|---:|
| Native | 15,864 | 504 | 16 | 16,384 | 130 |
| Qwen | 150,195 | 1,448 | 0 | 151,643 | 1,195 |

The [reader](../../../radial/stream_actions.py) used the rectangles and their order with every label removed. Within each vocabulary all spellings were distinct. Overlapping ordinary spellings across vocabularies are intentional. Six strings transferred in both directions through the actual PNGs. User content retains its original Unicode scalars and cannot set a model role. This changed the stock Qwen segmentation on a decomposed accent and on a string containing literal internal markers. Both original and destination sequences are in the [record](result.json).

## Reading from the intermediate field

For each of four frequency blocks, store the normalized Walsh transform of the weight rows. Apply each block directly to the hidden state, projecting to 320 dimensions for the three less frequent blocks. A four-way butterfly combines these values. The resulting field contains one coordinate per position of the orthogonal code. The opposite sign in each balanced pair is implicit. A final inverse transform and the training permutation recover the scores for visible actions. On input, a signed sum of the same rows recovers each embedding. The [implementation](../../../radial/stream_field.py) accepts an in-process field intervention before the inverse and resolves feedback from the actual glyph sequence.

We tested the [8,192-step model](../preview/README.md) on the original four prefixes. Over all 16,384 input addresses the maximum embedding difference was 5.33 × 10⁻⁷. The 157 positions produced 2,572,288 scores, at most 1.44 × 10⁻⁵ apart. All 157 maxima agreed, all 128 generated symbols survived visual feedback, and all four stops and output PNG hashes matched. The separate substitution of a single Walsh word at the first decision changed action 271 to action 32 (A). This tests editability. It earns no answer credit.

Both decoders use 79,524,480 parameters. Three warmed passes over the four prompts gave median times of 7.15 s for the compact path and 6.49 s for the field on one shared CPU thread. The field ranged from 4.52 to 6.69 s. No speed claim follows from this timing. The [test](../../../research/check_stream_actions.py) follows the [fixed protocol](../action-plan.md). The evidence concerns a change of coordinates. Language ability needs a separate comparison.
