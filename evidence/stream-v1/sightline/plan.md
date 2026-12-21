# Reading a page, asking again and changing one mark

[Reader](../../../equisymbol/sightline.py) · [Conversation](../../../equisymbol/visual_dialogue/sightline_session.py) · [Full page](article.png)

These checks exercise a working conversation with the unmodified eight-billion-scale partner. A question can arrive as an image or a stream of marks, even when no source page is attached. We use complete responses from the public interface with fixed questions. There is no answer key or example list in the application. These demonstrations have known answers and cannot serve as independent estimates of accuracy. The [separate document comparison](../reading-field/protocol.md) covers that question.

## Cases chosen before generation

1. Ask in print why ice floats. If the reader stops, request a Chinese translation in print in the same conversation. Save the first stream. Open that file as material in a new conversation and ask which substance it mentions.
2. Ask for the connection between 林 and 木 in one sentence, first as print and then through exact alphabet recovery. Switch to the Chinese interface. Read the printed output on a narrow display as well.
3. Ask which of two resistors has the smaller resistance. Present the values 8 and 5 by typing a page. Replace just the 8 by a 3 in the editable glyph stream and ask again. The answers should change from B to A. This tests directional sensitivity with no change in wording. Both readings start without history.
4. Open a complete image of page 69 of the visual-language paper. The frozen [edition](https://github.com/lachlanchen/EquiSymbol/blob/6b863944044e051bb1c68c1aa9e4d7f9e6745113/paper/glyph-stream/nature.pdf) has SHA-256 b98afb16008772381afc0c909012e0c25688d5d36ddfdf6bfb222c676e7d0a08. Use its complete 2.4× raster with no selection of the table, transcription or text layer. Ask how many more Chinese drawing requests Action got right than Convolution (77 − 53 = 24), then ask for the number of signs Action wrongly diverted (56). Use the 2,560-position picture budget. Reopen the downloaded page with all its marks and positions. Request the number again with the short document reader. In this mode only the question is decoded from its alphabet.
5. Open the earlier [calendar](../../../equisymbol/sight_ui/examples/calendar-page-0.png) and its first [pictured question](../../../equisymbol/sight_ui/examples/calendar-question-0.jpg) as two images. Load the same question directly through the ordinary Python reader as an additional check.

## What has to agree

Record the complete original answer, including early stops, errors and clipping. At each browser decision compare the marks sent before feedback with the emitted visual path, through the stop. Verify both the PNG and glyph stream downloaded by the browser. Check that the page makes a lossless round trip through the editable representation. Independently form each prompt in Python, including the preceding visual answer when a follow-up is requested. Compare fresh decoding against the browser. Publish any disagreements. Exact cached and fresh decoding can differ because the arithmetic order changes. The fresh decode never substitutes for the live reply.

Use one NVIDIA RTX 4090 D, one host core, at most 20 GiB of host memory, no swap and a 20-minute limit including loading and both sets of calls. Measure whole-board energy over the entire exercise and distinguish it from power or energy per reply. Keep private session identifiers out of the record. No validation questions, label file or old research outputs enter the conversation.
