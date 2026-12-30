# Ask about a short story

This is an experimental English reader. On [two accounts of 55 films](../evidence/stream-v1/parallel-stories/) it returned an exact answer on both accounts for 33 of 106 questions. It sometimes writes a plausible answer that contradicts the page. Check the story before relying on a reply.

Run `tools/ilm-story` from the EquiSymbol checkout with one free GPU on the training workstation. The language weights, adapter and story reader must be installed locally. This English writer takes one self-contained question about a short text. It has no conversation history or network connection.

```bash
tools/ilm-story --page story.png --ask "Why did the character leave?" --out reading
tools/ilm-story --page reading/page-proposed.eqg --read reading/question.eqg --out replay
```

For a typed story use `--passage "…"` in place of `--page`. Both `--page` and `--read` accept PNG, JPEG, WebP, UTF-8 .txt, EQG glyph packets or JSON arrays of native token IDs. Keep a page within 4,096 marks and a question within 256. The camera locates print on its own. A readback mistake can change a name or the meaning of a question. Check the readbacks when you supply pictures.

Open `reading/index.html` locally. Select a writing step to see the marks produced together. The numbers describe the decision to write that strip. They do not tell you whether the answer is true. The compact reader also shows its own choice, with a highlight when it can point to the page. This is a second prediction. The language writer can disagree with it.

* `answer.png` and `answer.eqg` contain the writer’s output when it returned marks. The picture is cut from the trained alphabet without retyping its text.
* `page.png` and `page.eqg` retain the original visual evidence. Replaying the **proposed** page uses the recognised shapes, which may differ from the original.
* `trace.json` records every strip and its position, the action that stopped writing, unknown input marks, model identifiers and file digests. Keep all these files private when the source is private.

The language writer can draw only the 704 marks in its output alphabet. The input packets can preserve other shapes. The default maximum is 192 marks. A cap is reported even if the visible fragment looks complete. The `--compare` switch also runs the compact character writer. None of the commands replaces an answer or selects one using a reference.
