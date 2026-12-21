# Ask for a drawing in a document

Use this command for an upright page of horizontal text with small inline drawings. One request returns one location. The drawing might be an old form of a character, a stamp or a private symbol. You need no name for it.

Use the [reading desk installation](../reading-desk/usage.md) and run from the repository root. The experiment uses a local copy of Qwen3-VL-8B-Instruct, a trained drawing detector and EquiSymbol glyph packets.

```sh
python -m equisymbol.quote_mark \
  --page evidence/stream-v1/reading-desk/parcel-en-0.png \
  --text 'Which mark was placed on the parcel at dispatch?' \
  --visual --out /tmp/dispatch
```

Read the returned drawing in `answer.png`. Compare its original location in `reply.json` with `page.png`. Inspect the copies `reading-0.png` and `reading-1.png` where available. The red letters are temporary. The answer contains the original pixels. A missed or incorrect rectangle cannot be repaired by the second reading.

To experience the effect of changing the mark, use the [second version of the ledger](../reading-desk/parcel-en-1.png) and another output directory. To ask in Chinese, try the [Chinese pages](../reading-desk/pages.md).

```sh
python -m equisymbol.quote_mark \
  --page evidence/stream-v1/reading-desk/parcel-zh-1.png \
  --text '到货时仓库盖了哪个图章？' \
  --visual --out /tmp/arrival
```

The page can also come from a saved glyph packet. For the question use one of `--text`, `--image`, `--tokens` or `--glyphs`. With `--visual` a typed question is printed before reading. A question without a reversible spelling uses its pixels. On success, `command.eqg` records the chosen temporary letter and `answer.eqg` carries a single source glyph. The latter can enter another reading. If there are no proposals, the answer packet is empty. When there are proposals, the highest-scoring one can still be wrong. Keep the page and compare the result with the surrounding text.

By default `--method cycle` compares two assignments when possible. Use `single` to inspect the first reading or `all` to use all cyclic assignments. The detector and temporary alphabet cover up to twelve sites. The [comparison](README.md) concerns edited passages with short questions. Use the [general reader](../reading-desk/usage.md) for prose replies.
