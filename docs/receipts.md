# Check the amounts on a receipt

Open a photograph. The reader looks for the subtotal, tax, total, cash and change. For each suggestion, compare the original crop on the left with the generated glyphs on the right. Open **Inspect input and output** to see the whole receipt and its highlighted locations. A question mark means the model could not choose a location. Even a clear number can come from the wrong line.

[![Local receipt reader in English. Total 13,000. The discount appears in the tax row.](../evidence/stream-v1/receipt-transfer/portable/en-US.png)](../evidence/stream-v1/receipt-transfer/portable/en-US.png)

In the [Lawson photograph](https://commons.wikimedia.org/wiki/File%3AReceipt_from_Lawson_in_South_Tangerang%2C_Indonesia_with_QRIS_CPM_%282025-09-02%29.jpg) the total is 13,000. The reader selected the right occurrence even though the payment repeats that amount. It also copied the discount of 2,000 into the tax field and missed the printed zero for change. The tax is 1,387. [See the original crops](../evidence/stream-v1/detector-transfer/). The receipt photographed by VulcanSphere is from Wikimedia Commons under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The screenshots include a resized view, highlighted selections, crops and model output.

## Start locally

From the root of a full [EquiSymbol checkout](https://github.com/lachlanchen/EquiSymbol) on Linux, use a Python environment with CPU PyTorch. A single process loads the published weights. There is no separate page checkpoint, book collection, GPU or API key to set up.

```bash
python -m pip install -r requirements-stream.txt
python -m equisymbol.receipt --check
python -m equisymbol.receipt
```

Open [the receipt reader](http://127.0.0.1:8269/) on that computer, choose an image and press **Read amounts**. Press Ctrl+C in the terminal to stop it. Set `--port 8270` to use another port. The server binds to loopback. Avoid exposing it on a network. The page accepts a single JPEG, PNG, WebP or positioned EQP up to 32 MiB. Images can contain up to 36 million pixels. Use the original, uncropped image when possible.

**Save glyphs** keeps the answer as an EQG strip. Missing fields retain their place in this strip. Save the evidence as well if you need to recover the original receipt positions. With the server running, this [client](ilm-client.md) writes a new folder for one photograph.

```bash
python ilm_client.py --mode receipt --document shop.jpg --out check-shop
```

## Process several photographs directly

No server is needed for the batch command. Prefer a new private directory. The saved records may include identifying material from the image.

```bash
python -m equisymbol.receipt --out review monday.jpg tuesday.png wednesday.eqp
```

`review/review.jsonl` has one line per input, in the order supplied. Each successful item points to a numbered folder containing a full record, a location overview, the generated glyphs and a crop for each selected location. A missing value is JSON null. Amounts are strings, so separators and printed zeroes survive. A rejected image has its own entry and the process returns a nonzero status. Check the index before using the results. The command refuses to overwrite the review directory.

```python
from pathlib import Path
from equisymbol.receipt import Reader

reader = Reader.load()
reply = reader(Path("shop.jpg"))
print(reply.record["values"])
print(reply.record["fields"][2]["box"])  # total, in the upright image
reply.save("shop-evidence")
```

The [fitted model](../evidence/stream-v1/detector-transfer/) works best on receipts like the Indonesian CORD training set. It predicts 24 possible locations, reads their marks and assigns a location or absence to each field. Its alphabet covers decimal digits and four punctuation marks. It does not check currencies, discounts, or arithmetic. Verify each amount against the paper before entering it into an expense record.

The [installation test](../evidence/stream-v1/receipt-transfer/portable.json) ran the published Python code with a temporary home, isolated imports and 31,928,474 bytes of versioned assets including the glyph palette and font notices. It used installed packages on the same workstation. The raw photo and a positioned stream gave identical files. The batch kept both readings with a rejected image between them. English desktop and Chinese phone layouts were checked in Chromium on that machine.

## 中文使用说明

在 EquiSymbol 仓库根目录运行上面的安装命令和 `python -m equisymbol.receipt`。在本机打开[小票阅读器](http://127.0.0.1:8269/)，点击右上角的 **中文**，打开小票后选择 **读取金额**。无需输入问题或手动裁切。按 Ctrl+C 可关闭服务。

[查看手机布局](../evidence/stream-v1/receipt-transfer/portable/zh-CN.png)。每行左边为原图选区，右边为模型读出的字形。问号表示未找到相应位置，不能当作零。例图中总额 13,000 正确，但模型把折扣 2,000 当成了税额，原件上的税额是 1,387。请打开原图核对行名、金额和币种。模型主要使用印度尼西亚小票训练，中文界面不代表已验证中文票据的识别率。

批量处理可用 `python -m equisymbol.receipt --out review a.jpg b.png`。输出目录必须是新目录。先检查 `review/review.jsonl`，再打开对应编号的文件夹核对证据。
