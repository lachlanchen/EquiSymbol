# One model from image to reply

[Shared matrices](protocol.md) · [Six physical comparisons](../visual-language/studio.md) · [Training and evaluation](preparation.md)

Keep a single trained Tied network throughout a session. Accept ordered fragments of text, native tokens, EquiSymbol packets, uncut page images, previously exposed streams and single pictures. Return the native answer before interpretation. An optional reading can describe the marks and a complete one can travel by native tokens or a balanced orthogonal symbol stream. Preserve original crops separately from the writer's working cells. Expose source positions for lifted cells, the action boundaries and the actual stop. No prompt classifier, second model or replacement response can intervene. Image cuts require no user input. Edits are an optional way to change internal evidence.

## Deployment test

Run the audit only after the Tied comparison has frozen and scored its full evaluation. Keep the larger reference and the deployed reader. Use the same one-core CPU as the public command and an independently restored copy of the terminal writer. Use at most 8 GiB host, zero swap and 90 minutes. Include loading, process and warm task times, memory and artifact sizes. No product change follows from an interface check alone.

Use the first admitted WMT20 sentence per direction, then the first article per collection and its first question in earlier screen order in the 512-article study. Render the article in both archived views and use the same visible question as in evaluation. Read the actual production images. For the text path compare text, token, Walsh, saved strips and individual glyphs with their canonical pictured prompt. For a scan compare to replay with its own working marks. Use the original limits including the stop. Compare to the batched outputs separately and report any numerical or decoded differences. Never inherit a score across changed answers.

Also test putting an unnamed mark into the input, preserving a crop through an edit, reopening saved marks, sending the history back to the decoder, and decoding without text projection. Verify every visible cell of the output against the frames and every lift against the original coordinates and working pixels. Test a direct answer with and without the optional spelling step. Report malformed or failed calls. Keep all benchmark content, drawings and outputs private.
