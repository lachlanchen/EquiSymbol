# Read print and check the answer against the picture

[Local application](../../../equisymbol/reading_lab.py) · [One forward pass](../../../equisymbol/coupled.py) · [How the reading was checked](protocol.md) · [中文操作](#中文操作)

A traveller asks which letter appears beside Statue Square. The reader writes **K**, marks a region and hands back [a piece of the original sign](examples/station-word.png). Open that piece as a new page and ask which letter it shows. On this example the reader returns [K again](examples/word-again.png). The spelling and the first crop both come from the reader. The second reading shares its language model. Check against the photograph, even when they agree.

[![Both locations on the Central station directory and the answer K](examples/station.png)](examples/station.png)

Try the [disagreement](examples/street.png). For Li Yuen Street (East & West) the printed reply is [C](examples/street-answer.png) and the extracted pixels read [B](examples/street-word.png). The bright region and orange rectangle are separate predictions. The saved crop contains the original pixels, without the overlays. Neither prediction certifies what caused the reply.

## Install on one GPU

The desk runs on a local Linux workstation. For a fresh installation use Python 3.10, the [listed fonts](../local-illustrations/usage.md), a 24 GB NVIDIA GPU and the verified Qwen3-VL-8B-Instruct snapshot. The first run indexes the typefaces. The [file list](../../../reading-lab-files.txt) selects the application and its dependencies.

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git reading-lab
cd reading-lab
git show HEAD:reading-lab-files.txt | git sparse-checkout set --no-cone --stdin
git checkout
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.reading_lab --device 0
```

With the model already cached, omit `--download`. Use `--folder PATH` on the last two commands to select another verified copy. Open [the local desk](http://127.0.0.1:8198/) on that workstation. For a remote machine forward the port with `ssh -N -L 8198:127.0.0.1:8198 user@workstation` and open the same address locally. Ctrl+C closes the server. Sessions share the model. A new tab can evict an older session once two tabs are in use.

* Start with [a question alone](examples/words.png) or add a picture. **Ask** supports [conversation and follow-ups](../reading-desk/usage.md). A question can come from text, a saved stream, token IDs or a picture. A glyph packet (`.eqg`) can retain an unencoded mark as pixels.
* Choose **Station guide** and **Read print**. Open **Inspect both locations**. Save the predicted [mask](examples/station-mask.png), [spelling](examples/station-answer.eqg) or [original word](examples/station-word.eqg). Select **Open crop** to use it as a new page. Try **Open a question** with [the same question in glyphs](examples/question.eqg). This [reading from a stream](examples/stream.png) recovered the same bytes.
* Choose **Historical forms** and **Find forms** for [an example with 水](examples/water-forms.png). [Open the illustrated reply](examples/water/answer.eqg) or [inspect the comparison](examples/water-observation.png). These are retrieved records. The reader can [choose the wrong character](../reading-desk/#ask-for-the-forms-of-a-character) and misdescribe the strokes.
* Choose **Receipt** on a whole photograph. The separate [five-field reader](../amount-reader/) searches for printed amounts. Inspect each source. For example, even the [alternative trained on unfamiliar proposals](../detector-transfer/) read a discount as a tax.

## 中文操作

在上面的本地页面中可切换中文。直接输入问题即可，不必上传图片。选择**地铁出口**，点击**看图找字**，再展开**查看两处定位**。在[这次手机布局的实测](examples/station-zh.png)中，读者询问皇后像广场的出口，模型答 K。可以另存字形流，也可以把原图裁片作为下一页。回答和裁片可能矛盾，请核对原图。历史字形取自有出处的图版，排列只展示所选例子。

## What one shared reading saves

The [regional head](../regional-evidence/) predicts a mask. The [word head](../printed-address/) predicts a distribution over rectangle boundaries. They use one observation of the question and page in the same adapted Qwen model. A generated spelling can finish before either location is inspected. Ordinary conversation bypasses this update. The two heads have 107,585 and 107,845 parameters. The comparison loaded 8,796,608,297 parameters in all. The application adds 6,065,637 CPU parameters for receipts, bringing its count to 8,802,673,934.

Three passes over 24 questions on three historical photographs alternated the two conditions on one RTX 4090 D. Each clock starts from JPEG bytes in memory and includes forming the glyphs. Separate calls decode a photograph twice. Shared calls decode it once. Display, file output and model restore are outside the clocks.

Pass | Two calls (s) | Shared (s) | Ratio
---|---:|---:|---:
1 | 38.648 | 21.810 | 1.77
2 | 38.826 | 21.664 | 1.79
3 | 38.762 | 21.837 | 1.78
All 72 | 116.235 | 65.311 | 1.78

All 72 pairs of observations agreed on the answer packets, visible spelling and stop, mask, box, crop and scores. The comparison used 30.90 seconds to load and peaked at 18.47 GB allocated on the card. The board meter recorded 32.35 kJ for the combined job including setup. Attribution of that energy to either arm is unavailable. The conversation retained 2,550 positions across an interrupted inspection and a subsequent successful one. The [original receipt](same.json) also compares saved historical answers. Its in-memory tuple comparison returns false on all 24 historical answer objects because JSON reads the arrays as lists. The [independent comparison](verify.json) recovered every historical answer and all 48 packet and preview digests under JSON serialization. The [browser record](browser.json) checks the downloaded masks in both PNG and raw pixel form, the glyphs and all five receipt decisions. The receipt photograph stays local. These checks concern computation and file fidelity. The preselected examples provide no new estimate of accuracy.

## Sources

[Central station, August 2022](../printed-address/sources/station.jpg) by FAIWOODAS Shaumi, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File%3AHK_%E4%B8%AD%E7%92%B0%E7%AB%99_Central_MTR_Station_exit_sign_August_2022_Px3.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Its crops, overlays and image portions of these screens are adaptations under the same licence. This photograph records a historical display. See the [other two photographs and licences](../printed-address/examples.md) and [credits for the individual 水 drawings](../local-illustrations/examples/readings.json).
