# A paired test of shape and identity

The 82,882-parameter reader receives the physical question and, where
provided, a separate subject. It predicts both ends of a span. The
[training set](preparation.json) has 575,309 requests over 325,598
heads and 254,821 families. Both trials started from identical weights,
made 9,032 updates with 2,301,236 training exposures, and used a single
4090 D. Both reached minimum calibration loss at epoch four.

|Representation|Correct spans among 20,463|Mean negative log probability, nats|Seconds|State bytes|
|---|---:|---:|---:|---:|
|[Ink](ink.json)|20,458|0.001319|82.0|335,208|
|[Four coded coordinates](code.json)|20,456|0.001401|87.2|335,208|

The [choice](choice.json) follows calibration loss. The controls have
the same number of trainable parameters. A hash of each glyph assigns
its coordinates, with 20 extra glyphs sharing a code in 27,015 shapes.
Physical addresses stay distinct. A 16 by 16 reduction preserved distinct
values across this particular inventory. Neither outcome guarantees
unique codes for future alphabets.

Calibration uses held families with controlled question wordings.
[Checks](checks.json) cover the visual palette, partition and training
order. The [transfer test](plan.md) asks whether the first pass also
works under untrained wording and when an entry must be used to compose
a complete answer. An accurate span can still name the wrong character
when its alphabet reading is unknown.
