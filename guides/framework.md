# Build with the visual language model

[中文](framework.zh.md) · [Ask the reader](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=en&sample=ferry) · [Compare historical forms](https://lachlan.lazying.art/EquiSymbol/forms.html?lang=en) · [Inspect printed input](browser-lines.md)

An illustration of a character can be the answer. For example, a question about the seal and bronze forms of 水 calls for two different pictures in a specified order. Converting both pictures to the same character code would erase the distinction. EquiSymbol keeps the pictures through prediction. A spelling is an optional reading of the result.

## One intermediate representation

| Stage | What passes to the next stage | What to inspect |
|---|---|---|
| Typed text or tokens | A stream of rendered glyphs | Several token pieces may contribute to one glyph. |
| Photograph | Ordered regions from a visual front end | Check rectangles, line breaks and attached whitespace. A wrong split changes the question. |
| Arbitrary sign | One supplied crop, with no name required | Preserve the original pixels if the reader proposes an uncertain identity. |
| Context | Learned measurements at visual positions | Compare the same page with a different question or a covered region. |
| Answer | Selected source intervals or newly drawn glyphs | Check each returned image and whether the model stopped by itself. |
| Interpretation | Optional text, with unknown or ambiguous pictures retained | A faithful reprint cannot distinguish names that share pixels. |

The [Python pipeline](../evidence/stream-v1/ilm/distribution/readers/documents/alphabet/relations/desk/pipeline/) combines modalities in a single request. Its components serve different jobs. The span reader can quote a passage. The writer can also introduce shapes from its own drawing bank. The [historical atlas](../evidence/stream-v1/ancient/chronicle/) needs a separate collection of original forms. A picture outside the drawing bank can be copied from the input without adding it to the bank.

## Try an intervention

1. Open the visual reader above. Keep the passage fixed and ask about a different part. Compare the selected source cells. A highlighted phrase can be longer than the answer.
2. In the atlas, request two periods and then reverse them. Match the returned drawings to the source record. Correct order tests the request and the lookup. Establishing a historical claim also requires checking that source.
3. With the [writer](model.md), pass a page as an image. Supply a single unusual drawing as a mark when you want to preserve its boundary. Recover the [visible draft](visual-drafts.md), change a glyph inside a complete decision and resume from that decision. Compare the ink before projecting either answer to text.
4. Use a verified correction to [continue training](teach.md). Keep a copy of the original weights and check unrelated abilities on examples left out of the course. A [local browser edition](private-edition.md) can carry compatible compact weights.

## Where efficiency comes from

The [compact passage reader](../evidence/stream-v1/page-encoder/glance/) costs under one per cent of the full reader's weights. It loses accuracy. The [shared output layer](../evidence/stream-v1/page-encoder/writing/glyph-law/translation.md) uses 193,440 weights to select a drawing where a dense layer uses 9,658,624. The complete writers still have 54.68 and 64.15 million weights. Shared preserved much of the dense writer's translation score but missed the stopping requirement. The original model remains available because [arithmetic also deteriorated](../evidence/stream-v1/page-encoder/writing/glyph-law/retention/).

Equal distances in a code do not make words equally likely. In a hierarchy, a group of 256 pictures needs more initial probability than a group of 97 if every picture should start with an equal share. Learning then changes those probabilities according to context. [The controlled symbol tests](../evidence/stream-v1/symbol/) compare this general family of designs with a strong simpler baseline that shares its input and output weights.

## What the model learns from other networks

[Joint embedding predictive architectures](https://arxiv.org/abs/2301.08243) train a predictor to anticipate representations of hidden parts of an input. Our [reader experiment](../evidence/stream-v1/jepa/) asks which hidden features would change if a question were present. The teacher and predictor can be removed at inference. Average Chinese MLQA accuracy improved slightly against a blocked gradient. The comparison with displaced targets and the result on traditional Chinese print were inconclusive. Prediction increased training cost.

In the [oracle-bone experiment](../evidence/stream-v1/heritage/oracle/eyes/), Qwen supplied visual similarities during training. The small encoder runs alone against reference pictures. The [illustrated dialogue comparison](../evidence/stream-v1/illustrated-dialogue/) separately used the Qwen language network as a writer. That system pays for the larger network at inference. No result here establishes a general conversational replacement or a hundredfold improvement at equal quality.
