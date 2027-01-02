# A glyph from another date

[Plan](protocol.md) · [Complete record](check.json) · [Twelve-line job](../notice-glyphs.jsonl) · [Operating instructions](../../../docs/linked-pages.md)

An edit to one of the two dates changed the answer to a question about that date. We made the edit between reading and answering. The original input picture remained intact on disk. The reader then used the edited sequence of paired marks directly.

![The pool notice](../single-writer/examples/notice0-page.png)

![The question](../single-writer/examples/notice0-ask.png)

## The same pictured question

The first two calls read the whole printed notice and question. Subsequent requests assemble intervals of those readings. Starting at zero, position 69 contains the zero in 30. The first change takes the one at position 28. The second uses both positions 28 and 29 in place of positions 68 and 69. Neither operation changes the month. Restoring the page takes the earlier file as input. The fifth question uses only the first reply and asks “Which date appears in the response?”

| Reading | Sought | Returned | End | Both layers | Exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original](answers/01-original.png) | 30 July | [30 July](answers/03-reading.png) | eos | [Stream](answers/03-reading.eqr) | Yes |
| [One digit](answers/04-original.png) | 31 July | [31 July](answers/05-reading.png) | eos | [Stream](answers/05-reading.eqr) | Yes |
| [Two digits](answers/06-original.png) | 18 July | [18 July](answers/07-reading.png) | eos | [Stream](answers/07-reading.eqr) | Yes |
| [Restored](answers/01-original.png) | 30 July | [30 July](answers/08-reading.png) | eos | [Stream](answers/08-reading.eqr) | Yes |
| [Prior answer](answers/03-original.png) | 30 July | [30 July](answers/09-reading.png) | eos | [Stream](answers/09-reading.eqr) | Yes |

The controller compared the two sets of pixels in every selected interval before scoring the answers. The earlier [shared fit](../single-writer/) also followed one edit, in a typed notice. Here the ordinary application has separate weights for reading and other tasks. This example was designed to exercise the interface. It does not estimate general accuracy or show that the model understands dates elsewhere.

## A sign without a keyboard entry

[Original mark](answers/10-original.png) · [Between the letters](answers/11-original.png) · [Recovered mark](answers/12-original.png)

We inserted the first selected northern gate sign from the [English notice](../glyph-studio/trial/en-0.png) between two letters, then kept just the central mark. Both layers were compared in their original dimensions. The historical form of 樊 is a reproduction of the public-domain bronze drawing [on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:%E6%A8%8A-bronze.svg).

The selected drawing kept both layers through insertion and extraction. This is a test of transport. It supplies no name, historical reading or translation.

The separate foreground process took 43.00 s including loading, execution, file verification inside the application and teardown. The [independent controller](../../../research/field_batches/intervention.py) read 12 complete streams. It ran serially with no training or answer recovery. The same isolated reader remained unchanged.
