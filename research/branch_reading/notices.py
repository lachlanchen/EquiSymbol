"""Preserve every attempt on the separately authored question sheets."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import torch
from PIL import Image
from equisymbol.branches import __main__ as cli, forms, exchange
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from . import study as b

INPUT = "a98e81ebbad6394b8b0e13c25a5644baa5c9619c1f447cbab11d736dfbb171fc"
RULE = "2907c89ad82853a3eca38f8cdc956d8fadf43e04f6f88acdfec7b7f3bd5aca68"


def verify(log, folder):
    record = json.loads((folder / "reading.json").read_text())
    for key, value in record["files"].items():
        assert sha256((folder / key).read_bytes()).hexdigest() == value
    assert record == json.loads(json.dumps(log))
    return record


def cold(row, folder, expected):
    with TemporaryDirectory() as dest:
        wall = []
        args = ["--passage", row["p"], "--question", row["q"]]
        for value in row["options"]:
            args += ["--option", value]
        for i, src in enumerate(
            [args, ["--page", str(folder / "page.png")], ["--stream", str(folder)]]
        ):
            out = Path(dest) / str(i)
            clock = perf_counter()
            status = subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "equisymbol.branches",
                    "--study",
                    *src,
                    "--out",
                    str(out),
                ],
                text=True,
            )
            wall.append(perf_counter() - clock)
            assert all(expected[k] == v for k, v in json.loads(status).items())
            verify(expected, out)
        return wall


def main():
    torch.set_num_threads(1)
    config = b.A / "notices.json"
    rule = b.A / "notices.md"
    b.c.check(config, INPUT)
    b.c.check(rule, RULE)
    assert cli.AUDIT and b.read("recount", cli.AUDIT)["confirmed"]
    target = b.A / "notices"
    t, bindings = b.begin(
        "exchange",
        config,
        rule,
        b.R / "notices.py",
        b.S / "__main__.py",
        b.S / "exchange.py",
        b.path("recount"),
        *b.model_files(),
    )
    records = json.loads(config.read_bytes())
    assert len(records) == 8
    target.mkdir()
    clock = perf_counter()
    model, spec = cli.restore(study=True)
    setup = perf_counter() - clock
    ledgers = []
    checks = []
    for i, row in enumerate(records):
        for face in (0, 1):
            src, bands = forms.print_page([row["p"], row["q"], *row["options"]], face)
            for adapt in (False, True):
                letter = ("standard", "enlarged")[adapt]
                key = f"{i+1}-{face+1}-{letter}"
                pic = (
                    src.resize(
                        (src.width * 3 // 2, src.height * 3 // 2),
                        Image.Resampling.LANCZOS,
                    )
                    if adapt
                    else src
                )
                box = target / key
                tick = perf_counter()
                log = cli.respond(model, spec, pic, adapt, box)
                wall = perf_counter() - tick
                details = verify(log, box)
                checked = False
                if "sheet.eqg" in log["files"]:
                    page = exchange.unpack(box).page
                    assert png(page) == png(pic) == (box / "page.png").read_bytes()
                    again, rebuilt = exchange.view(model, page, adapt=adapt)
                    assert (
                        rebuilt and rebuilt.packet == (box / "sheet.eqg").read_bytes()
                    )
                    assert again.record | {} == {k: log[k] for k in again.record}
                    assert again.payload == (box / "answer.eqg").read_bytes()
                    assert again.image == (box / "answer.png").read_bytes()
                    ink = Carrier.receive(lexicon(), again.payload).ink
                    assert len(ink.cells) == len(log["source_boxes"])
                    for cell, coords in zip(
                        ink.cells, log["source_boxes"], strict=True
                    ):
                        assert (
                            cell.original().convert("L").tobytes()
                            == pic.crop(coords).tobytes()
                        )
                    assert log["stop"] == "complete"
                    checked = True
                else:
                    assert log["choice"] is None
                    (box / "page.png").write_bytes(png(pic))
                if i == face == 0 and not adapt:
                    assert checked
                    checks = cold(row, box, details)
                source_hit = False
                if checked and log["choice"] == row["correct"]:
                    top, end = bands[row["correct"] + 2]
                    if adapt:
                        top, end = top * 3 // 2, end * 3 // 2
                    # Independently compare the ink of the chosen option with its printed panel.
                    rows = log["source_boxes"]
                    hits = Image.new("L", pic.size, 255)
                    for coords in rows:
                        hits.paste(pic.crop(coords), coords[:2])
                    gold = Image.new("L", pic.size, 255)
                    gold.paste(pic.crop((0, top, pic.width, end)), (0, top))

                    def crop(im):
                        from PIL import ImageChops

                        bounds = ImageChops.invert(im).getbbox()
                        return png(im.crop(bounds)) if bounds else b""

                    source_hit = bool(crop(gold)) and crop(hits) == crop(gold)
                files = {
                    p.name: sha256(p.read_bytes()).hexdigest()
                    for p in sorted(box.iterdir())
                }
                ledgers.append(
                    dict(
                        key=key,
                        source=i,
                        face=face,
                        view=letter,
                        stop=log["stop"],
                        choice=log["choice"],
                        ordinal_hit=log["choice"] == row["correct"],
                        ink_hit=source_hit,
                        verified=checked,
                        seconds=wall,
                        files=files,
                    )
                )
    totals = {}
    for view in ("standard", "enlarged"):
        rows = [x for x in ledgers if x["view"] == view]
        totals[view] = {
            k: sum(x[k] for x in rows) for k in ("verified", "ordinal_hit", "ink_hit")
        }
        totals[view]["forms"] = len(rows)
    assert len(ledgers) == 32 and len(checks) == 3
    b.emit(
        "exchange",
        t,
        bindings,
        proof=cli.AUDIT,
        reader=spec,
        load_seconds=setup,
        fresh_seconds=checks,
        totals=totals,
        forms=ledgers,
    )
    print(totals, flush=True)


if __name__ == "__main__":
    main()
