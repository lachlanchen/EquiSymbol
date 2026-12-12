# Keeping the spelling when letters look alike

The same three A shapes can stand for Latin A, Greek alpha or Cyrillic A. Both the water radical and the word for water also have the same outline here. The image of `AΑА水⽔` is compatible with 3 × 3 × 3 × 2 × 2 = 108 spellings in our [font index](../README.md). Reading the pixels alone cannot identify the author's choice.

An optional [file format](../../../../radial/stream_aliases.py) stores the ordinary visible stream together with the rank of the spelling among those possibilities. For that line, seven bits suffice. The [proof](../../../../research/formal/StreamHomographs.lean) gives the lower bound on conditional fixed-width storage and a mixed-radix construction. The bound assumes both parties know the same renderer and the mode. It concerns the choice alone, before framing, byte rounding and a checksum. A mixed frame also permits a pre-existing drawing at each matching position. A drawing can be left unlabelled even when it coincides exactly with a known glyph.

## Round trip

The [registered check](plan.md) enumerated 124,770 printable individual Unicode scalars in blocks of 128, including a shorter last block. We recovered every RGBA cell, original spelling and token address in both alphabets. This exercise tests the alphabets and the files. It does not test whether either language model knows what a character means.

| Alphabet | Original addresses | Visible stream bytes | With spellings |
| --- | ---: | ---: | ---: |
| EquiSymbol | 423,026 | 186,556,015 | 186,631,486 |
| Qwen | 324,425 | 194,541,295 | 194,616,766 |

For each alphabet, 253 of 975 blocks needed a choice. The ranks used 1,846 bits and occupied 396 bytes after rounding within blocks. The header and checksum add 45 and 32 bytes per block, so most of the extra 75,471 bytes came from framing. The checksum detects damaged files. It cannot authenticate who supplied a reading.

The [test](../../../../research/check_stream_aliases.py) also round-tripped every one of the 108 spellings, then added a [tablet sign](../../clay/sources.json) from P239304 and an unlabelled picture matching the A outline. Both remained pictures. The [results](result.json) record seven malformed or incompatible files rejected for each alphabet, 449.4 seconds on one CPU core, 498,941,952 bytes peak memory and zero swap.

## Try the three views

[Download the sample with spellings](author.eqh) or [only its pictures](naked.eqg). Open either file in the [workbench](../../desk/README.md) with the native font index. It opens on the images. The first file also offers **Use saved spelling**. The [browser example](../../desk/reading.json) includes three extended letters already rendered as pictures. Mixed mode uses 13 choice bits here and preserves their status as pictures. The files share the same displayed cells.

![Five ambiguous letters in the visual workbench with their possible Unicode readings](variants.png)
