# Is it the picture, the reading, or their agreement?

On [the repeated paragraph questions](../result.json), supplying both the damaged photograph and the glyph reader's projected text improved exact answers relative to either alone on the local Qwen3-VL-2B partner. A visual prefix changes token positions and may alter how tersely the network answers. The difference alone cannot show that the letters in the photograph mattered. A short answer can also be right after reading the transcription alone.

## Intervention

Hold all 172 damaged pages and the 344 original questions, the reader, decoding, prompt format and scoring fixed. Use the [archived outputs](../freeze.json) for the paired intact condition and single-source controls. Preserve the same role markers, request text and photo dimensions in the first two interventions.

1. Supply a blank white image with the identical geometry and the reader's original transcription.
2. Keep the transcription but replace the picture with the other article assigned by the original source-exchange control. Resize that photograph to the recipient's pixel dimensions to keep the same visual positions.
3. Keep the original photograph and insert that other article's projected reading. Leave the actual question unchanged. Unlike the two image controls, this can change the prompt length.
4. Pair the real photograph with the original *unjoined* camera lines. This removes just the learned choice of how to connect words and paragraphs.
5. Pair the real photograph with the published article text. This diagnostic measures the residual headroom from transcription.

Keep the earlier one-image requests, system settings and visual feedback, including fixed stopping limits and the same exact image preprocessor. Record every input and failed request. Compare the photograph transaction and the entire projected text byte for byte with the earlier run before presenting it. The blank and substituted images must have the same patch count as the original. Declare any ineligible intervention explicitly and account for every question. Do not choose donors by reading any answer.

## Outcome

In each language require a strictly positive lower bound on intact advantage in exact answers against both the same-size blank and the incorrect reading for evidence of useful information from both sources. Report the mismatched photograph separately because it may introduce conflicting facts. Compare all other conditions to the same intact pair. Report exact with a natural stop, both correct, answer F1, stops and response lengths. Use paired article percentile intervals from 10,000 PCG64 draws, seed 125398. Reconstruct all inputs and visual feedback independently. Include position-preserving cost, whole GPU board counters when available, and a replay of actual requests. If either source fails to help, retain explicit controls in the interface. Keep all visible response streams and original benchmark passages local. This is a follow-up on known documents. No model tuning.

Single RTX 4090 D with up to 21 GiB allocated, two CPUs, 20 GiB RAM and three hours for all decoding. One CPU core, 5 GiB RAM, two hours per verification or scoring job. No swap.
