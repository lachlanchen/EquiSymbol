# Keep a mark without choosing its name

In the [local writer](http://127.0.0.1:8180/write?lang=en) select any cell of the question or the supplied page. On a keyboard, use Tab to reach a strip. The arrow keys move along the strip. Press Enter to enlarge a mark and Escape to return. For an answer, choose a cell and open **Inspect cell**.

**Append to question** puts the selected picture after the last typed part. **Use for selected reply cell** replaces that cell and keeps the other marks. The edit is separate from the original prediction. Continue writing to pass the edited pixels back to the model. If you started with a file instead of text, save the mark and insert it after changing to text input.

## Three exports

* PNG retains the exact displayed dimensions and RGBA samples of a single cell. Page segmentation may already have changed the area that counts as a cell.
* HTML holds a scriptless strip of images. Reopening a strip needs no character table or suggested reading.
* EQG stores the reversible EquiSymbol address with any necessary local pictures. A canonical printed letter can have a shared address. A previously unseen picture can refer to the attached bytes in its own stream.

The [input handler](../../../../../../radial/stream_mark_desk.py) accepts one PNG, without a text field, location hint or prior interpretation. The [browser check](../../../../../../research/check_stream_mark_desk.py) moves an original multicolour mark with partial transparency through both fields, downloads all three forms and compares every channel after reopening. It also replaces one answer cell with one source cell. Test fixtures exercise controls and do not measure the model.

A separately verified [collection of historical examples](../../../../heritage/oracle/eyes/interface-plan.md) can add two buttons. Visual comparison needs no proposed character. The optional modern reading uses a separate classifier. Both operate on the **original** in the left pane. Selecting a drawing in the right pane changes what will be downloaded or inserted. Neither action rewrites a question by itself.
