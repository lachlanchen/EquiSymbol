# Reverse two drawings without transcribing either

![The two forms in the desktop viewer](desktop.png)

The question asks for two forms of 樊. The reader has returned the [bronze and seal forms](../point-and-read/examples/0-standard/compact/answer.png), in that order. A second question requests the forms in the opposite order. Can a reader arrange the first answer by hand and recover the second?

## Try it in the browser

1. Save the [first answer](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/evidence/stream-v1/point-and-read/examples/0-standard/compact/answer.eqg). Keep the extension `.eqg`.
2. Open the [glyph viewer](https://lachlan.lazying.art/EquiSymbol/marks.html). Choose **Open EQG** and select the file. Select the second drawing. Press **Collect this cell**.
3. Select the first drawing and collect it too. Press **Export EQG**. Open the saved file and compare it with the [actual answer to the other question](../point-and-read/examples/1-standard/compact/answer.png).
4. Compare the drawings at full resolution. The new file and the answer use different compression. Each contains the same two 128 × 128 images in the same order.

The desktop and [phone layout](phone.png) both produced [this new stream](desktop.eqg). The two downloads from the model are recorded answers. The viewer decodes them locally. In this exercise you choose the order. [The original study](../point-and-read/) tested whether the trained reader itself followed a change of order.

## Which marks survived?

In offline Chromium, we opened 18 answers on each layout. We inspected the full-size canvas for each mark and checked the dimensions and all four colour channels against its recorded digest. The digests in display order reproduced the packet's stream digest. All 58 marks matched on both layouts. **Save full EQG** returned the original file byte for byte in 36 of 36 checks.

* The [two drawings](../point-and-read/examples.json) come from the first English gain in a controlled question set. We reversed the two drawings from the first answer, exported them and read that file again. The images and order matched the independently recorded second answer.
* Five short numeric answers came from [one question about a count](../marked-evidence/example/002/answer.png) and [four requests with two pictures each](../visual-desk/#two-pictures-and-four-questions). The question about company keys appears in both.
* We included all six English and five Chinese answers with an output file from [the two illustrated worked examples](../retained-answers/#a-worked-example-in-two-languages). These include errors. Three refusals have no answer packet. A refusal says nothing about whether the passage actually contained an answer.

This checks compatibility on the selected files. It gives no new accuracy measurements. Both layouts used the same Chromium build on one computer. The phone view uses a narrow viewport and touch emulation.

[Results with every mark digest](result.json) · [Browser test](../../../research/visible_packets/round_trip.py) · [Viewer source](../../../docs/marks.html)

To repeat the check, use a checkout with Python and Playwright Chromium installed. Choose a new output directory.

```bash
python -m research.visible_packets.round_trip .local/check-answers
```

The public-domain [bronze](https://commons.wikimedia.org/wiki/File:%E6%A8%8A-bronze.svg) and [seal](https://commons.wikimedia.org/wiki/File:%E6%A8%8A-seal.svg) images are from Wikimedia Commons. The script labels follow that collection. The test measures image selection and order. Historical dating requires separate evidence.

## 在浏览器里重排字形

保存[第一份回答](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/evidence/stream-v1/point-and-read/examples/0-standard/compact/answer.eqg)。在[字形查看器](https://lachlan.lazying.art/EquiSymbol/marks.html)切换到中文，选择「打开 EQG」。先选第二幅图，按「收集这个字形」，再收集第一幅图。选择「导出 EQG」，重新打开，和[模型给相反问题的回答](../point-and-read/examples/1-standard/compact/answer.png)逐幅核对。这里的两幅图都是「樊」，只存一个现代汉字就无法检查图形的顺序。
