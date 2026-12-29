# What the application must return

The benchmark uses real search pages whose content is private. To make the application check inspectable, use these additional public inputs. They do not enter training, a score threshold or the choice of weights. These are usability tests, not evidence of population accuracy. The application has no sample database.

## Questions fixed before opening the reader

Make two Chinese notices with a heading, three sessions, a telephone extension, a location and three named speakers. Use the same type and layout. The first is about a workshop in 海棠书院. Set the start of the session on lettering to 14:20, the room to 青竹厅 and the teacher to 林乔. In the second notice change these to 16:45, 松风厅 and 孙岩 while leaving the other entries intact. Show each complete notice without annotation. Ask in order

1. 字形设计课几点开始？
2. 字形设计课在哪个厅上课？
3. 谁教字形设计课？

Also rasterize the entire first page of the [previous research article](https://github.com/lachlanchen/EquiSymbol/blob/834bf2c511cc07d654202e843dba0fb4c210027d/paper/glyph-stream/nature.pdf), SHA-256 `c82fdbc135d45eeaf4cdd360c13d285ceb749a0391a03a466cf8c8301b449833`. Ask “What is the article title?”, “How many Chinese logic questions were there?” and “How many seconds did the 8B writer take on 128 warm quotation calls? Give the number only.” The reference strings are “Reading and returning glyphs before transcription”, “1,389” and “99.84”. Keep the original page as a small PNG specimen. Disclose the project relationship and count the notices separately.

Run the compact reader alone on CPU and the same reader alongside the 8B writer on one GPU. Use the application HTTP route in both sessions and a real browser. Record the actual answer image, strip, stop, selection and transcription. Where available, record both wide and guided replies. Use the same stopped, normalized exact test as the public comparison. Report how many questions change to the correct new answer after the edit. Also require identical numeric strings for time and count fields after NFKC and whitespace trimming, preserving decimal and time separators. Show the first query even on failure. Do not edit model replies.

## Interchange

Try a typed source, an anonymous glyph stream, native token IDs and a question image. Exercise reuse, clear, download and both desktop and narrow screens. Ask for a direct translation without an attached document (“Translate into English: 这座桥是去年建成的。”) and an illustrated character without any example in the input (“Please show the oracle bone and seal forms of 馬.”). Check the drawings and translation separately. A photograph or unknown shape must remain available in its original pixels when it is emitted as a quotation. Keep a desktop screenshot and mobile screenshot. No model or page service remains running at the end.

Bound each check to one service, 20 GiB RAM, zero swap, 15 min and at most one GPU. No hosted language service, no supplied box, no page transcription beside the question, no correction pass. The private shelf is optional and never used to distribute a book page.
