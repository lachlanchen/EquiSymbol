# Fixed paper, variable reading

The [crossing check](crossing.md) requires the same second page for every question and prefix in a pair. In a photograph the glyph reader sees two streams. The original crops come from the input page. The [proposed reading](../../../equisymbol/turn_reader.py) can depend on the question.

Before generation, distinguish the original input and its physical crops, which must agree, from the sequence of proposed glyphs, which could change when a new strip arrives. Report the number of changes in the proposed stream over the same completed transfers as the bit calculation. Check that digital inputs preserve one proposal. This measures a possible route of influence. An unchanged sequence of best guesses does not imply unchanged optical states.
