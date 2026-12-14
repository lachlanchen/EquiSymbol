# Are automatic rectangles alone sufficient?

The [continued reader](../result.json) recovered 92/192 English answers on separate print but 69/192 on clean cuts and 67/192 on damaged cuts. Its comparison with the [four-table model](../../../crops/) changed two aspects of the reading. The scalar input included one predicted character at every position, even at artificial separators. The earlier comparison preserved geometry and applied a [7,811-parameter line model](../../../../flow/). It also tokenized the complete request in one call. A mismatch here can affect a language result even when the ink has the same predicted identity.

### Reconnect the layout without changing the model

Keep the [same 344 continuous-print pages](../freeze.json) and all their scalar estimates. Only a position created by the camera as a nonphysical separator may change. It can denote a newline, a space or no character. Keep the original picture addresses, all observations, line boxes and every visible character. Read one English or Chinese article with two original questions at each of two print qualities. Use the frozen 79.52M assistant, the same generation limit, real output pictures and natural stop.

Primary method uses the existing line model supplied only with geometry and the new scalar readings. Compare with unchanged scalar readings, a space at every separator, joining all lines without separators, and the earlier camera's boundary decisions applied to the new readings. All use the previous separate-field tokenizer. Also encode the last condition with the whole request tokenizer for direct comparison against the old publication. Record any differing prompts, lost source lengths and changed answers.

### Interpretation

Use the original exact grades, both-correct articles, character edits and token edits. Resample whole articles with replacement 10,000 times per language and edition. The primary suggestion passes if every edition saves character edits on average over raw readings with a strictly positive paired 95% lower bound in both languages and if each of its four both-correct totals is within three articles of the adapted four-table result or better. For comparing both-correct rates, show all paired intervals against raw readings and against the larger model. Report fixed-policy, camera and tokenizer controls separately. The isolated character and translation conditions are unchanged by construction and inherit the original results. No new fitting, calibration or article selection.

Passing admits an optional compact reader for a separate transfer check. Failure keeps the original reader and calls for error localization at ink positions. The comparison is exploratory and uses earlier development material. Use one 4090 D with 21 GiB allocated, 20 GiB host limit and two CPU cores for at most three hours. Each verification uses one CPU and up to 5 GiB, no swap. Raw source data and replies are retained locally.
