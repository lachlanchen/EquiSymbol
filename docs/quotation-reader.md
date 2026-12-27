# Ask for the exact line

A timetable has two closing times. Which one is for Saturday? Give the reader a page and a question. The highlighted strip shows where the model looked. Open the actual marks at full size, including symbols that have no available character code.

![Chinese question and original ink selection on the local desk](../evidence/stream-v1/quote-desk/whole/original.png)

## Run on the research workstation

The public [glyph reader](https://lachlan.lazying.art/EquiSymbol/eyes/) is a separate browser model. The quotation desk requires the experimental weights and scanner in the local installation. A fresh clone contains the verification records and code. The two checkpoints remain private.

```bash
python -m equisymbol.quotes --reader whole --study --serve
```

Open [the local page](http://127.0.0.1:8199/) on that machine. The process runs in the foreground on the CPU. Stop it with Ctrl+C. For a different reader, stop the first process and restart with `--reader empty`. Use the language switch for English controls. The task language is Chinese.

- Enter a passage or paste a photo of horizontal lines. Separate fields let a photographed passage and a typed question share one request.
- Use **Try an example** to try the printed notice. Switch the question, or edit the weekend time in the passage and read again.
- Inspect the selected region before quoting it. The model may point at a plausible but irrelevant phrase. An unrecognized page, a decision to withhold and an answer are separate outcomes.
- Save the EQG file to preserve the source marks. Open it in another field to read those marks again. No manual character boxes or Unicode transcription are required.

## Run once and keep the evidence

```bash
python -m equisymbol.quotes --reader whole --study \
  --passage '市图书馆周一闭馆。周二至周五，阅览室上午九点开放，下午六点关闭。周六和周日，阅览室上午十点开放，下午四点关闭。' \
  --ask '阅览室周末下午几点关闭？' --out weekend
```

Replace `--passage` with `--passage-image notice.png`, `--passage-glyphs answer.eqg`, `--passage-file notice.txt` or `--passage-tokens ids.json`. The same suffixes work with `--ask`. The token file is a JSON array of the scanner's native content IDs. Text and IDs are typeset first. The network sees pixels. The parser also accepts `--form` for a single page using the study's question and passage labels. Choose a fresh output directory each time.

The files `selection.png` and `positions.json` show the location and result. A completed quotation includes `answer.png` and `answer.eqg`. A decision to withhold has no answer image. Only a contiguous run of up to 128 marks can be returned. Use short, flat, high-contrast passages. Free explanations, arithmetic and multiple disjoint selections need a different interface.

## Which reader?

Use `whole` to force a selection on a readable page. Use `empty` to let the model withhold. Both are experimental. On four short notices in the [workbench checks](../evidence/stream-v1/quote-desk/), each got 7 of 8 original answers. The second model withheld on four unsupported questions. Its accuracy was much lower on DuReader Checklist. Across 997 questions printed twice it returned 433 quotations, 165 of them correct. Check the highlight before relying on any answer.

[Location experiment](../evidence/stream-v1/whole-intervals/) · [Refusal experiment](../evidence/stream-v1/empty-interval/) · [Browser checks](../evidence/stream-v1/quote-desk/) · [Longer questions and illustrated history](one-reader.md)
