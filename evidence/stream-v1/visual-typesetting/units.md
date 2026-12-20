# Why choose a row before deciding how to print it?

A dictionary row can be returned as a single image or as a line of movable letters. Adding the second option could change which row wins. Consider a row with probability 0.52 and another with probability 0.48. Only the first can be typeset. Giving letters 55% of its mass leaves 0.286 on letters and 0.234 on the image. Either now loses to the other row. A reader graded on finding the right passage first should choose the first row, then give its letters.

The [writer](../../../equisymbol/visual_dialogue/letterpress.py) uses this order. For a row of mass *p* it assigns *pg* to the letters and *p*(1 − *g*) to the original image. Here *g* is zero on an image with no typesetting. The total for each row and the chance of stopping are unchanged. Both forms must yield the same row when read back from the output pixels. That row number is the feedback to the next decision. Consequently, summing over every possible choice of format along a given sequence of rows recovers the sequence probability, including its final stop. This identity would require a new argument if the feedback depended on the format. Joint training can still change the row probabilities.

[Eleven Lean results](../../../research/formal/TypesetReturn.lean) cover these statements and the consequences of ambiguity in print. The [proof check](proof.json) records the compiler, inputs and axiom dependencies. The claim about row selection applies at one decision. It does not make greedy decoding optimal for a complete answer.

## Where a letter has no unique reading

With the [specified fonts and alphabet](method.md), the [inventory](inventory.json) printed 29,022 characters. Ten others were unavailable. Of 28,985 distinct images, 28,949 have one label, 35 have two and one has three. Latin A and Greek Α share an image. So do 墫 and 壿. A deterministic reader supplied with just those pixels must make a mistake on at least one member of each such pair if it always supplies a letter.

The browser shows the printed marks and their source row. It supplies a text reading only when every cell has a unique exact match. The output stream retains the individual marks in either case. This test measures ambiguity under a fixed printing procedure. A different font may separate some pairs or introduce new ones.

The [enumeration](../../../research/visual_typesetting/inventory.py) took 11.73 seconds on one CPU. The first service wrapper reported exit 143 after writing its file. A fresh run finished normally in 11.15 seconds and reproduced the fonts, code bindings, full stream hash and all alias groups. Neither run used evaluation answers.
