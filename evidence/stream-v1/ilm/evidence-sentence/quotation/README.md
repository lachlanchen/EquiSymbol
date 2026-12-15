# Preserve the whole sentence

A short span can point to useful evidence in a long sentence. The earlier [sentence selector](../) could identify a supplied interval, but its surrounding framework used a standard reply address limited to 96 glyphs. The [quotation path](../../../../../radial/ilm/quotation.py) returns up to 16,368 glyphs with a single address, a visual answer, an optional reading and one source location per glyph. It can be used by any selector.

```python
from equisymbol import ILM
from radial.ilm.quotation import quote

page = ILM().stream("水 flows downhill. " * 12)
reply = quote(page, 4, 140)
assert reply.copy.apply(page.blind()).visual == reply.visual
assert reply.copy.apply(page.blind()).projection.text is None
```

A separate selector may also pass a [visual selection](../../../../../radial/ilm/evidence.py) to `deliver(tape, selection)`. A valid selection must match the requested positions and the corresponding image. The returned copy binds the page, the original position and the original pixels. Its six-field address covers a document of up to 262,144 cells. Longer answers than one folio require separate quotations. Applying the copy to a changed page raises an error. The digests check consistency, without authenticating an untrusted source.

## Geometry of an address

The [existing interval code](../../../../../radial/stream_horizon.py) writes the start and the length minus one as three base-64 digits each. For a digit $a$ each of the 64 coordinates $x$ holds the parity of the bitwise intersection of $a$ and $x$, followed by its complement. Every 128-bit field has exactly 64 ones. If two digits differ, flipping a bit of $x$ where they differ pairs each agreeing parity with a disagreeing one. The fields therefore differ at 64 bits. The triangle inequality gives unique nearest decoding after at most 31 flips per field. A half-distance tie is rejected. The packet occupies 96 bytes, excluding the three integrity digests and the source itself. The construction uses no trainable address table. Equal distances apply within each digit. Two complete packets differ by 64 times the number of differing digits.

## Delivery on existing pages

[All 296 development questions](../inputs.json) from [WikiQA](https://aclanthology.org/D15-1237/) retained their original candidate ranges and rendering outcomes. The five unavailable pages account for 35 of 2,733 sentences. All 2,698 available sentences, containing 356,192 cells, matched the original ink and every source position. Of these, 1,784 were longer than 96 cells and the longest contained 625. On every sentence, flipping 31 bits in each of the six fields still recovered the original position and all returned pixels, a total of 501,828 corrected bits under that pattern.

The check took 18.51 seconds on one CPU core with 367.6 MiB peak memory and zero swap. No relevance labels or model scores enter delivery. These results establish faithful transmission of chosen bounds. The earlier sentence accuracy is unchanged.

[Protocol](protocol.md) · [Receipt](result.json) · [Verification](../../../../../research/check_ilm_quotation.py) · [Corruption and provenance tests](../../../../../tests/test_ilm_quotation.py)
