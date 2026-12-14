# Inspect the drawing before naming it

Each output directory contains two pictures of the same missing positions. `raw/ink.png` is the restorer's own drawing. `printed/ink.png` is the learned printer's version. Either directory also holds the complete page. With `--pictures-only` the caller gets images without a readback or a symbol packet. Drop this option to obtain the separate name suggestions.

```sh
python -m radial.clarify_glyphs \
  --release 87904df9e7125aa780c67b72cfe16d60cd6ed55de8fd062eb21cdf24ef0454ef \
  --text '甲□文主要刻在龟甲和兽骨上。' --marker □ --pictures-only --output drawings
```

Point `--stream` at a previous HTML page or packet and use `--holes` with zero-based indices to try this with your own images. A source picture outside the missing positions retains its original size, colour and alpha.

| Supplied context | Raw | Printed | Suggested text at 0.8 | Warm median |
|---|---|---|---|---:|
| [甲□文](examples/oracle/input.png) | ![One raw mark](examples/oracle/raw.png) | ![One printed mark](examples/oracle/printed.png) | Unnamed → 影 | 61 ms |
| [M□on](examples/moon/input.png) | ![Raw o](examples/moon/raw.png) | ![Printed o](examples/moon/printed.png) | o → o | 97 ms |
| [s□□n with two anonymous drawings](examples/opaque/input.png) | ![Two raw marks](examples/opaque/raw.png) | ![Printed ig](examples/opaque/printed.png) | Both unnamed → ig | 69 ms |

The first completion is wrong. The context calls for 骨. The name reader puts about 98.7% on 影 **given the printed pixels**. That number measures how it reads what the printer drew. It cannot tell whether the writer chose the right missing character. Compare the [raw page](examples/oracle/raw-answer.png) and the [printed page](examples/oracle/printed-answer.png).

The [three inputs](protocol.md) were fixed before the live check. Six independent one-core commands took 1.69 to 2.53 seconds each. Turning readback on or off left the returned pixels unchanged, as did replacing the pictures hidden at the missing sites. All visible copies of the unknown translucent mark survived, including colour values under zero opacity. These are interface checks on examples. See the [comparison across paragraphs](../) for accuracy.

[Timings and output hashes](replay.json) · [Command](../../../../../radial/clarify_glyphs.py) · [Checks](../../../../../research/check_stream_printed_fill.py)
