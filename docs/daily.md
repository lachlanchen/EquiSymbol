# EquiSymbol Daily

Open **EquiSymbol Daily** from Applications on the training workstation or run `ilm-daily`. The terminal shows a local address when the models are ready. Leave it open while reading. Press **Ctrl+C** there when finished.

Start by typing. **Chat** can draft a message, translate it or revise it in the next turn. No picture or file is required. Ask for a change without retyping the entire message. Check the names, dates and numbers before using the answer.

[Desktop conversation](../evidence/stream-v1/day/screens/desktop-chat.png) · [中文对话](../evidence/stream-v1/day/screens/phone-chat.png) · [Measurements and errors](../evidence/stream-v1/day/)

## Read a screen or document

1. Paste a screenshot, drop a file or choose **Open a page**. For a trusted PDF select the page with the information you need. Only that page reaches the reader.
2. Choose **Quick read** for a short answer. It sends framed text to the trained Lines model. For a photograph a learned selector chooses between Lines and the local Qwen companion. **Lines only** always uses our reader and works best on a single block of English prose. The reader takes each short question separately.
3. Choose **See source** on a located answer. Compare the highlighted marks with the proposed text. A location shows what the reader selected. Check whether it answers the question.
4. For a summary, a Chinese passage or a discussion, switch to **Chat**. Use **Continue in chat** when the previous short answer should be included in the new context. The answer names the writer. Chat uses the local Qwen model. EquiSymbol converts typed language into ordered marks, preserves unnamed forms and returns the answer as glyphs.

**To glyphs** runs our Hands camera on the picture. Select a mark to see its reading or select the reading to see where it came from. Two downloads preserve the original cuts and the proposed glyphs. **Use glyphs** passes the proposal on with its unknown shapes. If you edit the text, **Use edited text** sends that spelling, including any squares you leave in place. Click the attachment to return to the photograph.

[Read a line](../evidence/stream-v1/day/screens/desktop-lines.png) · [Inspect a glyph](../evidence/stream-v1/day/screens/desktop-glyphs.png) · [Read page two](../evidence/stream-v1/day/screens/phone-answer.png)

## Files and conversations

Use **Picture question** to supply the question itself as a picture or glyph file. Accepted sources include PNG, JPEG, WebP, one page of a PDF, UTF-8 text, Markdown, JSON integer lists in `.ids` files and EQG or EQW packets. **Glyphs** exports a picture and the actual reusable EQG answer. Unnamed ink need not have a Unicode transcription.

Each tab keeps its own conversation in memory. Changing a source starts another thread. Save a text copy before reloading or closing the tab. **Ctrl+K** starts a new conversation. **Esc** stops a generation. Later questions omit replies that reached the output limit. Maximum input size is 16 MiB per file. Chat accepts at most four pictures, 16 turns and 12,288 input pieces per call. A long answer stops at 768 new pieces.

## Terminal and scripting

Start the server once. The default address is [127.0.0.1:8269](http://127.0.0.1:8269/) on the machine running it. The browser version opens automatically unless you add `--no-browser`. On a remote workstation use your existing SSH connection to forward the local port.

```bash
ilm-daily --no-browser
```

In a second terminal use your own messages or files. Choose a new directory for each saved result.

```bash
ilm-say 'Write a note asking Jo to meet on Thursday at 14:30.' --out note
ilm-say 'Change the time to 16:00 and translate it to Chinese.' --resume note/conversation.json
ilm-say 'What reference number is printed here?' --source receipt.pdf --page 2
ilm-say --mode glyphs --source paragraph.png --out scan
ilm-say --mode lines --source scan/proposed.eqg 'Who conducted the study?' --out answer
```

Omit the message to read standard input. `--question-file` accepts an image, text or a stored glyph question. `--json` prints the response record with the reader and stop condition. Exit status 3 means a reply was incomplete or unavailable. `--out` keeps the precise files, the output text and a local conversation file for eligible replies. The latter includes the source and message history. Open only trusted documents and resume files. Protect saved directories as you would the original material.

## Which model is running?

The launcher uses **Qwen3-VL-8B-Instruct** on this workstation. `ilm-daily --writer 2b` uses the smaller Qwen3-VL-Instruct companion. `--writer 8b` loads the larger one. `--writer native` runs Lines without either companion and disables open chat. Only one desk can occupy this address and GPU at a time. `ilm-daily --check` verifies local files without generating a reply. The local weights and book material are separate from the public source code.

Use **Lines** for offline English reading on the same installation with `ilm-open --lines`. Use the [reading desk](document-reader.md) for book search and historical forms. The local models can misread a character, miss a passage, make arithmetic errors or produce convincing unsupported details. The daily app has no live web search.
