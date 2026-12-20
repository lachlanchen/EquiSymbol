# Ask a question with two pictures

[Open the local reader](http://127.0.0.1:8187/see?sample=train&lang=en) · [看图阅读](http://127.0.0.1:8187/see?sample=train&lang=zh) · [All sixteen replies](browser.json) · [Inputs](../../../equisymbol/sight_ui/examples/) · [Source](../../../equisymbol/see.py)

李明坐火车去了哪里？ The question asks where Li Ming went by train. The model sees a JPEG of this question and a separate PNG of a railway note. Both have ordinary printed characters. The detector finds the lines and marks. A reader uses both sequences to select a span. It returns the original regions and their working glyphs. Spelling is available when each glyph has a known name.

[![The first image puts Li Ming on a train to Wuhan. The model shows 武汉 in the selected ink and its working glyphs.](first.png)](http://127.0.0.1:8187/see?sample=train&lang=zh)

Use **Swap facts** to exchange the destinations. The question file stays identical. The model now selects 苏州, the other destination. **Next question** changes the person and keeps the page. You can change either image independently, paste a screenshot over a box, enter a paragraph, or open a saved glyph stream. Try [the second image](second.png), [the phone view](phone.png), the [original ink](photo-0.eqg) and [returned glyphs](train-0.eqg) from the first reply.

## What the check found

Four notes each have two versions and two printed questions. These are authored interaction checks made after training. The sixteen model calls returned thirteen exact spellings. Two replies omitted *the* in *the bakery*. In the other miss the model chose 赵敏 for the person who returned the blue umbrella. That was 张博. The question camera also read 伞 as 仐 on the four umbrella requests. The observations alone do not establish why the reader chose the wrong person.

[![The model highlights the borrower of a red umbrella when asked who returned the blue one.](wrong.png)](http://127.0.0.1:8187/see?sample=umbrella&next=1&lang=zh)

Seven of eight question changes and seven of eight fact swaps changed the answer glyphs. The [browser check](../../../research/sight/browser.py) replayed the portable packets and verified the original RGBA bytes at all 74 selected rectangles. An ordinary file upload returned the same first answer. Reusing it as a new source gave 武汉 again. A separate typed travel note yielded *Zurich*. No page text, expected word or question transcription accompanied the paired image requests. These examples exercise selection from the page. The [larger paragraph test](../visual-phrases/) gives better evidence of accuracy. Free composition is a [separate task](../visual-language/).

## Run on a machine with the local research assets

```sh
python -m equisymbol.see --port 8187 \
  --manifest .local/stream-v1/visual-phrases/bound/model.json \
  --sha256 93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc \
  --cpu-proof 1c9cc5d35c753688fcbf8b0a0e7ba4ec443c36297c231a08c8691ad5b1d5e8e4 --catalogue off
```

This command needs the trained Bound release. The weights stay on the research workstation. The reader runs on the CPU. At the loopback address, each **Read** call has its own source. It leaves the open document in the Book desk unchanged. The training catalogue on the installation is used only by the separate book search. The reader expects horizontal lines of upright print and can select incorrect evidence. The highlight gives the selected coordinates. The downloadable stream contains native cells. The canvas scales these for display. **Hide text** hides the spelling on the screen. It does not strip it from the response.

With the local server running, use `python -m research.sight.browser --output .local/check-two-pictures` to repeat the check in Chromium. The [original inputs](../../../research/sight/examples.py) use Noto Sans CJK for pages and Noto Serif CJK for question images. Full-resolution attachments stay on the machine. Each request may contain up to 34 MiB of JSON including the base64 data, each image up to 24 MiB, and the source up to 8,192 marks. Combined inputs over 960 positions use the [long-page reader](../article-scale/) with questions up to 256 marks.
