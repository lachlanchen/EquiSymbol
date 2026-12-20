# The writing desk

[Open the desk on this workstation](http://127.0.0.1:8187/write) · [Select a passage instead](../sight/) · [Training and comparison](../tied-writing/) · [Command line](../tied-writing/writing.md)

The writer can draw, lift a run from the page or stop. Its first answer is a series of pictures. Each lifted mark retains its source coordinates. The optional text reading comes later and can be wrong even when the pixels are right.

### Try a new page

1. Choose **+ Page** and add a photograph with horizontal lines. Append a line break and a question, or use a second picture of the question. You can also paste text or import token IDs and glyphs.
2. Choose **Inspect input**. The camera finds the boundaries. Each cell keeps the original picture alongside the representation used for writing.
3. Select **Write**. Inspect a returned mark for its origin. Use **Ink sheet** to carry the marks to another request, including a drawing without a character code.
4. To try a different interpretation, change a working mark and run the question again. **Undo last edit** restores the measured reading. **Continue** can also start from a chosen point inside the reply.

## Sixteen requests with two photographs

The [complete results](notes.json) cover four short notes, two versions of each note and two questions per version. We used the same materials as the [separate passage-selection test](../sight/), so they measure behavior on familiar examples. The writer saw the page, a line break and the photographed question. There was no typed explanation of the task.

| Measure | Result |
|---|---:|
| Reached a natural stop | 10/16 |
| Wrote the exact answer and stopped | 2/16 |
| Correct on both questions about a page | 0/8 |
| Different output when the facts changed | 7/8 |
| Different output when the question changed | 7/8 |

The writer followed the workshop date from Tuesday to Friday. It also answered Tuesday for a question about a concert on Friday. A change in the output does not establish that the model understood what changed. Both screens below show the first request in a language, as [specified before the test](notes.md).

[![The first English request asks for Nina's destination. The writer returns the name Omar.](photos/parcel-0-0.png)](photos/parcel-0-0.png)

Nina took a parcel to the museum. The writer lifted another person's name from the second sentence.

[![The question asks where Li Ming went by train. The writer reaches its limit while offering unrelated advice.](photos/train-0-0.png)](photos/train-0-0.png)

The train question asks for 武汉. The writer produced unrelated suggestions and reached 48 decisions.

## Local installation

The loopback link works only on the machine running the service. The research installation has the trained visual models, camera, fonts, and book catalogue. A fresh checkout lacks these local assets. To reproduce the tested configuration with those assets present, use one process for all three views.

```sh
python -m equisymbol.see --port 8187 \
  --manifest .local/stream-v1/visual-phrases/bound/model.json \
  --sha256 93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc \
  --catalogue training \
  --cpu-proof 1c9cc5d35c753688fcbf8b0a0e7ba4ec443c36297c231a08c8691ad5b1d5e8e4 \
  --writing-decision 61c721ac4a2b6a2176fb36618f7d931b8557ba7b2526fec70dc6c1297c4ebf90 \
  --writing-interface d70455d8923beb1a7f656d64c755635e65fd120db2f06febc9457c6160b922bf
```

The [HTTP comparison](http.json) verified 21 calls against direct use of the writer on one CPU. It included input changes, reversal of an edit, continuing from changed output pixels, and reopening an answer. The first verifier passed a positional argument as a keyword. A second attempt compared clearing an edit with inserting an unprocessed crop, which has a different edit history. The corrected verifier used the public writing method and compared undo with a fresh reading of the original picture. The writer, training and selected questions stayed fixed. [Comparison design](protocol.md) · [Replay](../../../research/ink_studio/verify.py)
