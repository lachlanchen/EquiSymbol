# Read from the keyboard, from a picture or from the previous answer

[Common input](protocol.md) · [Visual writer](../visual-dialogue/) · [Executable](../../../equisymbol/reading_room.py)

Open the local web application with an actual visual model. Record the complete display of the first run of each writer. These short, deliberately varied cases illustrate behavior. They are not a benchmark. The travel notes are reused project illustrations. No answer or evaluation code belongs in the application.

* Start without a page. Ask the English translation example with its original punctuation, first directly and then as a picture. Download the first question as an EQG file and ask from that file without typing. Verify the received input bytes. Also return the first answer as page material and ask what time is given, when there is an answer to return.
* Ask what the character 水 looked like at different times using the English example, with no picture or dictionary supplied. Preserve mistakes. The illustrated dictionary task and free recall use different evidence.
* Take the pictured travel note with the unaltered Chinese question. Change just the note. Try the first page again using the saved positional stream. Verify the source material and complete replies. The two cities have traded places. The reader must decide for itself which one answers the question.
* Start from a Chinese question photograph without another page. This independent input says “小梁买了五个苹果，送给朋友两个，还剩几个？请只回答数字。” Supply no transcription to the model. Also test an ordinary typed question about an unfamiliar abbreviation and an uncued two-turn conversation. A follow-up is only available after a complete, retained turn.

Keep all messages, raw answer packets, stops, elapsed times, device memory, screenshots and request digests. Check the displayed and downloaded answers against the actual terminal model decisions. Report even a shortened or unanswerable response. Repeat the same set on the untouched frozen writer and on the original prediction update. Do not change the reader in response to a selected example or use the examples to certify general language competence.

One RTX 4090 D, 19 GiB allocated, one core with 20 GiB of host memory and zero swap. Allow 45 minutes per writer, including browser startup. Use loopback only, with a separate in-memory session per tab. Reset the conversation between independent cases. Use 192 steps per answer and the standard single-request greedy writer.
