# Whole-glyph printer

The [visual language package](../../../evidence/stream-v1/ilm/distribution/) loads this printer on the first call to `ILM().write`. Inputs consist of the question glyphs and an optional page. The writer chooses whether to draw from a print bank, lift original ink or stop. It consumes the chosen pictures on subsequent steps. It takes no answer string.

The terminal [training run](../../../evidence/stream-v1/page-encoder/writing/whole-ink/) produced **544,774 learned parameters** in `writer.safetensors`. The fixed print bank `paint.u8` stores 37,729 separate 16 × 16 grayscale images in 9,658,624 bytes. This storage matters even though the pixels are fixed. The [export](../../../research/publish_ilm_pen.py) checked every class and its inverse against the original training table. No example from the 55,829 separately addressed source illustrations contributes a drawing to this bank.

`unambiguous.i32` is optional during generation. Each little-endian integer denotes the single training code point associated with an image, or −1 for one of 214 collisions. A private-use code point has no established meaning outside its original convention. An unknown lift keeps the supplied image. Pass `project=False` to skip text recovery entirely. Keep [the two font notices](../tiles/) with the image data.

The model can repeat a source or give an incorrect answer. The fixed bank limits new drawings. An unrestricted input drawing can still be returned by lifting its original pixels. See the [independent checks and observed errors](../../../evidence/stream-v1/ilm/distribution/) and the [printer export hashes](../../../evidence/stream-v1/ilm/distribution/printer.json).
