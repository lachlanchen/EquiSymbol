# Illustrated answers on one CPU core

Quantizing the language backbone to eight bits preserved the requested name,
accented reading and two ordered illustrations in **279 of 320** requests,
the same number as the floating-point model. The 41 misses came from
pictures given without a typed name. The reader consults the same local
reference collection in both runs. The collection contains the original
illustrations. It supplies evidence and limits coverage.

|Input, 64 requests each | All four details, float → packed | Also cites a complete supporting field, float → packed |
|---|---:|---:|
|Typed, first set|64 → 64|60 → 60|
|Drawing, first set|43 → 43|40 → 40|
|Typed, second set|64 → 64|60 → 61|
|Drawing, second set|44 → 44|41 → 42|
|Direct question, second set|64 → 64|61 → 61|

The [original study](../../illustrated/) defines the five views, omissions
and interventions. The primary interval gives each family the same weight,
then shares its weight across views. Four-detail success is 86.59% with
either precision, difference 0.00 percentage points (paired 95% interval
0.00 to 0.00). Grounded success is 81.25% versus 81.77%, difference
+0.52 points (0.00 to +1.56). Both meet the [prior rule](plan.md).
Two views of a family can improve together. These results give little
evidence for a quality improvement.

In the original layout, 308 action sequences, 309 text strings, 318
picture sequences and all 320 stopping decisions matched. Relocating
the drawings on the page yielded 313 matching action sequences and 319
matching picture sequences. Preserve the actual output when citing a
reply. Pixel transport through the intermediate stream is lossless even
when a change of precision alters the selected address.

## Cost

The same 79,524,480 backbone parameters occupy 318,238,720 bytes in the
original file and 80,799,224 in the compact file. The 1,357,698-parameter
illustration adapter (5,438,376 bytes) and image sensors (6,923,265
parameters, plus 264,864 descriptor parameters) are unchanged. Account
separately for the shelf, program, fonts and libraries. Running the full
compact panel including the moved pages took 3,483 s with 670,482,432
bytes of peak host memory. The alternating two-model check reached
913,858,560 bytes. Neither phase used a GPU.

Three serial warm repetitions on each of the first two requests per
view gave median wall times of 6.26 s and 4.40 s from input to answer.
The totals were 211.65 and 145.20 s for 2,307 actions each. This
small runtime sample measures one CPU and one release.

[Input and emission hashes](freeze.json) · [Time and storage](speed.json)
· [All comparisons](result.json) · [Generation](../../../../research/emit_stream_compact_reference.py)
· [Scoring](../../../../research/grade_stream_compact_reference.py)
