# Selecting a printable spelling in 28 extra bytes

If an input drawing has only one printable name, its spelling is fixed. For 214 drawings, several names print exactly the same bitmap. The reader commits to one of them and returns the alternatives. It leaves unrecognized lifted images available in the original history.

## Storage

The [fixed order](../../../../../../../models/glyph-stream/lessons/aliases.json) contains 207 pairs of names, six triples and one group of four. Thus an arbitrary set of choices has $M=2^{207}\cdot3^6\cdot4$ possibilities. The smallest fixed bit width with room for all such choices is $\lceil\log_2 M\rceil=219$. The [encoder](../../../../../../../equisymbol/printable.py) records a [28-byte integer](../../../../../../../models/glyph-stream/spell/compatible.u8) in little-endian order. The remainder modulo the size of the first list selects its name. Divide by that size, then repeat with the next list. The [formal proof](https://github.com/lachlanchen/ImagizedLanguageModel/blob/4d367feb734e341b1abc26754f60ad2e294aa1f6/references/print_code.md) specifies when reading and printing recover the same mark.

| Stored component | Bytes |
|---|---:|
| 37,729 drawings | 9,658,624 |
| Unique inverse | 150,916 |
| Alternative names | 4,330 |
| Selections | 28 |
| Total data | 9,813,898 |

The 28 bytes are incremental. The total excludes the writer, reader code, runtime and any separate route for identifying source copies.

## Verification

The [encoder receipt](encoded.json) and [comparison](result.json) bind the data and programs. On one CPU core the compact map restored in 41.0 ms. Its choices matched the full restricted map for all 37,729 drawings and all 37,951 labels printed correctly. In a separate process we compared the first Shared history in each translation group and the first containing a copy in each group, with eight calls in total. A ninth call read an unfamiliar picture in an editable history. This cell kept its original pixels and had no display name. All nine checks passed.

Run `python -m equisymbol.printable "$history"` in the repository to see the names. Add `--no-copies` to leave every source copy as an image. The [spelling study](../) reports the translation scores of the equivalent restricted map. The match concerns the given bank. It provides no guarantee that the chosen spelling is right in context.
