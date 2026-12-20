# Ask a question about a picture

**Reproducing a reply.** The [grouped comparison](README.md) and the [single-request check](single.json) used identical input tensors. Individual requests reproduced the exact output packet in 29/52 original, 50/52 answer-trained and 48/52 prediction-trained cases. A batch score cannot guarantee the exact response you see here. Both updates improved paired reading and lost Chinese-to-English translation quality. Keep the original available when comparing an answer.

[Page layers](../positioned/protocol.md) · [What changes in training](method.md) · [Following a conversation](../picture-conversation/protocol.md) · [Command line](../../../equisymbol/visual_dialogue/__main__.py)

The local reader shows the page, the question and the marks selected by the model. The browser and the command line share one inference implementation. A photo stays a photo. A typed passage is printed first. This distinction matters if the original contains a sign that has no ordinary text name.

## Open the reader

Run the browser from the repository root with the local backbone, detector, fonts and glyph tables installed. The [runtime](../../../equisymbol/visual_dialogue/runtime.py) checks the files before restoring the reader. Use a free device. The GPU shares a lock with training.

```sh
python -m equisymbol.visual_dialogue.web --device 0 --model untouched --port 8193
```

Open [the Chinese page](http://127.0.0.1:8193/?sample=train&lang=zh) or [the English page](http://127.0.0.1:8193/?sample=parcel&lang=en) on the same computer. These links require the process above. The browser listens only on loopback. The example files contain the two input pictures. **Write reply** runs the model. **Swap page** changes only the page. **Swap question** changes only the question. Clear **Follow up** to compare independent questions. An answer can change when the conversation changes even if the page stays the same.

* `untouched` uses the original [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) weights with EquiSymbol input and output. The `answers` and `predict` options require their own completed local updates. The reader refuses an absent or mismatched update. Pass `--expected` and the update SHA-256 to pin a release.
* `--pointer` accepts the digest of the optional [visual selector](../visual-localization/). **Quote page** returns its selection separately. It consults the current page and question, with neither the generated answer nor any earlier replies in view. The marks are copies of the selected parts of the input. A selection can be wrong or empty.
* The text box prints the question by default. **Direct text** uses the backbone's text path for the question. The page stays visual. The model receives one fixed instruction about the role of each picture. There is no prompt-specific answer rule.
* **Follow up** uses the writer's own prior decisions. **New conversation** keeps the page and drops those decisions. Replacing a page or a mark resets the conversation. The context is limited to 3,072 positions. Shorten the conversation or use a smaller image if necessary. A limit of 64, 192 or 512 steps bounds each answer. A stop and reaching the limit have different indicators.

The service keeps the current and most recently used tab in memory. Starting another session evicts the oldest. Reloading starts a new one. Sessions inactive for 20 minutes expire at the next request. The service does not save the conversation to disk. Downloads may contain the original source.

## Inspect and change the input

Upload a JPEG, PNG, WebP, EQG packet or a JSON list of token IDs. For tokens supply a vocabulary name and integer IDs, for example `{"vocabulary":"native","ids":[65,66]}`. The second vocabulary name is `qwen`. The reader prints the resulting text. Printing requires an available typeface. An existing picture or a glyph packet can supply shapes that the typefaces cannot print.

**Show boxes** displays automatic word proposals on a scan. Detection can merge several letters or omit a symbol. An extra layer retains the rest of the page. The model sees the reconstructed image, including marks outside the boxes. **Edit marks** replaces or removes one rectangle. With overlapping detections, an unchanged neighbour can retain part of the erased mark. **Clip region** exports a rectangle selected by the user. The exported EQG can be uploaded again without naming the mark.

## Inspect the answer

The [output layer](../../../equisymbol/visual_dialogue/surface.py) chooses a path through the marks of the existing vocabulary. It sends each selected group to the browser before reading the associated feedback ID. It then joins byte fragments across groups and returns a glyph packet. **Inspect the writing** shows the unjoined marks and the actual question picture. **Save EQG** saves the joined answer. **Use as page** sends that answer back through vision. A reading can be absent when the last byte sequence is incomplete.

The generative vocabulary still bounds free writing. EquiSymbol gets unencoded pictures from the original selection or from an uploaded stream. These are different capabilities. A visual selection does not establish the truth of the generated statement.

**Files** includes the current turn, original input views, EQG files, and a JSON record with hashes, actions, boundaries and stop status. A follow-up record identifies its preceding context by digest. Replay of that turn also requires the earlier turns.

```sh
python -m equisymbol.visual_dialogue --device 0 --model untouched \
  --page-image equisymbol/sight_ui/examples/train-page-0.png \
  --question-image equisymbol/sight_ui/examples/train-question-0.jpg \
  --out my-first-reply

python -m equisymbol.visual_dialogue --device 0 --model untouched \
  --page-layout my-first-reply/page --question "请将这一页译成英文。" \
  --out my-translation
```

The command line takes an unused output directory. Use `--page-glyphs my-first-reply/answer.eqg` to read an earlier answer as a picture or `--replace 0=patch.png` to substitute the first detected region. The desktop study and component tests check file interchange and causal state. Accuracy requires separate evaluation on real inputs.
