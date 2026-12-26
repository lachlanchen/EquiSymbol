# Read a page, ask a question, then read the answer

Open a single local model in your browser. You can start by typing a question. No file is required. For reading a document, use an image, paste a passage or open a saved stream of marks. You can also attach an image of the question itself.

[Install](#run-on-one-gpu) · [Run in Python](language.md) · [Read a book](glyph-page.md) · [Teach it with paired pages and answers](teach-pages.md) · [中文](#中文)

## Run on one GPU

Tested with Linux, a 24 GB RTX 4090 D, Python 3.10, CUDA PyTorch and the system fonts listed in the [installation notes](language.md#start-on-one-gpu). The command below downloads the project files and the separate pretrained [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) backbone.

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git visual-language
cd visual-language
git show HEAD:ilm-together-files.txt | git sparse-checkout set --no-cone --stdin
git checkout main
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-volume.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.read_together
```

In a complete installation, use the last line alone. To reuse a local backbone, give the reader `--folder PATH`. Wait for [the local address](http://127.0.0.1:8198/) to appear in the terminal, then open it on the same computer. Use `--port 8202` if another application owns the port. Keep the terminal open. Stop the server and release the GPU with Ctrl+C.

## What to try

- **Ask freely.** Enter a question and send it. Try asking for a translation or a comparison. Leave the source empty.
- **Read a page.** Attach a photo, a saved EQG or a page of marks. The reader can preserve original marks in their positions. Inspect the source view to see which regions it found. You can ask about a table or request an explanation with the normal send button.
- **Find a phrase.** Choose **Paste text**, enter a paragraph and select **Use as source**. Type the question separately and click **Find answer**. With a source attached, this reads the passage and the question on one sheet. It starts a fresh reading each time. Expand **See the passage and question together** to inspect the input. This mode uses Plane with the complete-answer instruction and works best on short passages.
- **Read the reply.** On an answer, select **Use as source**. Then ask what the marks mean. Save the EQG packet to keep the marks, including any whose text label is unknown.

[![Two questions and the reader's visible sheet](../evidence/stream-v1/passage/browser/both.png)](../evidence/stream-v1/passage/browser/)

The two questions above differ by one character. The library first takes returns at the east gate, then at the west gate. The reader answers 西门 twice. It gets only the second day right. The [recording](../evidence/stream-v1/passage/browser/) preserves both responses and a second reading of the returned marks. These are repeatable interface examples. For measured accuracy, see the [paired reading study](../evidence/stream-v1/novel-pages/).

The backbone supplies the general visual and language abilities. EquiSymbol adds the glyph representation, learned image readers, page construction and writing controls. For ordinary vocabulary the model still uses pretrained tokens. Unencoded marks can travel in a saved visual stream. This does not establish recognition of every script or a reliable date for an ancient form. Check factual answers against the original.

## 中文

运行 `python -m equisymbol.read_together`，等终端显示地址后，用同一台电脑的浏览器打开。模型在本机运行。按 Ctrl+C 停止。

可以直接打字提问，也可以用照片或保存的 EQG 字形流。点**粘贴短文**，输入内容，选**用作原文**。在提问框里写问题，点**原文作答**。模型会把短文和问题排在同一页上阅读。点开答案下面的合成页面，可以核对它实际看到的内容。想自由提问或翻译，直接发送即可。

在答案下方选择**用作原文**，可以接着问这段字形的意思。保存 EQG 可保留暂时没有字符编码的图形。上面的图书馆示例中，两天的还书地点不同，模型两次都写了“西门”，只有第二次正确。请对照原文核实重要信息。
