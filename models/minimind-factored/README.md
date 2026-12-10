# MiniMind-3 factored dialogue control

An independently runnable 6,142,208-parameter student of the 63,912,192-parameter MiniMind-3 full-SFT model. Its output geometry is the original MiniMind vocabulary. The EquiSymbol story backbone is evaluated separately.

Run from the repository root with `python -m radial.factored_minimind "What color is the sky?"`. The tokenizer, tied factors and normalization weights are included here. The upstream data card lists Apache-2.0 and CC BY-NC 2.0 for the recovery corpus. See [source attribution](NOTICE.txt). Greedy generation uses the most recent 256 prompt tokens. Release SHA-256 digests in `release.json` are verified on every restore.

Chinese / English held assistant loss after compression: 1.3490 / 1.2553 bits per UTF-8 byte. The original teacher scored 0.5898 / 0.4982. This is an experimental compression checkpoint. [Full quality and timing results](../../references/tenfold.md) · [Upstream model and authors](https://github.com/jingyaogong/minimind) · [Apache 2.0 upstream license](LICENSE.upstream)
