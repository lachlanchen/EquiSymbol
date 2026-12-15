# One answer before two readings

Who put the first photograph in the album? The same question went to the writer before and after the two students traded places in the passage. These are demonstrations written for checking the interface, separate from the [language comparison](../). Each link opens the saved model output.

| Question | Expected | End | Read from ink |
| --- | --- | --- | --- |
| English | Tom | yes | [Ana took](examples/en-intact/bare/answer-000.png) |
| English, exchanged | Lee | yes | [Lee](examples/en-swapped/bare/answer-000.png) |
| Chinese | 小周 | yes | [林老师在湖边拍了三张照片。](examples/zh-intact/bare/answer-000.png) |
| Chinese, exchanged | 小李 | yes | [林老师在湖边拍了三张照片。](examples/zh-swapped/bare/answer-000.png) |

In all four cases the whole-glyph model produced identical actions and visible output with the spelling reader disabled, with the learned optical reader, and with the exact print table. Both interpretations were complete and agreed on all four replies. The model answered one question correctly. The Chinese answers repeated the same opening sentence.

## Inspecting or replacing the visual representation

On a training host that has the [terminal weights and atlas](../training.md), start in the repository root and use a fresh output directory.

```sh
fit=6d9366bb2e6d2d96b0d57751234a0398fa95e467dd53f4aa7ed867f4caa1f3fa
python -m radial.write_whole_ink --fit "$fit" \
  --question 'Who put the first photograph in the album?' \
  --source 'Ana took three photographs by the lake. Back at school, Tom put the first photograph in the album and Lee pinned the other two on the wall.' \
  --packet --output /tmp/whole-ink
python -m radial.write_whole_ink --fit "$fit" \
  --question-stream /tmp/whole-ink/question.eqg \
  --source-stream /tmp/whole-ink/source.eqg \
  --packet --read --unique --output /tmp/whole-ink-read
```

Use `--question-image` and `--source-image` for automatic segmentation. The native ID, Qwen ID and byte inputs use `-tokens`, `-qwen` and `-bytes` respectively. The question reaches the writer through its glyphs. A user can supply a coloured mark with no name. To read the response with a learned classifier, keep `--read` and remove `--unique`. The optional `--qwen-output` exports token IDs for readable runs. That last step uses the tokenizer. It makes no call to a Qwen generator.

The [four layouts](examples/result.json) include visual inputs, outputs, boundaries, spelling checks and separate binary streams. The [check](plan.md) took 29.06 s with one CPU core and no swap. These published streams can be inspected without the training host. The public repository contains the reproducible code and results. Full fitted weights reside on the research machine.
