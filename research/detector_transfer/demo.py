"""One previously registered external receipt, using the released commands unchanged."""

from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
import json
import subprocess
import sys

from . import study as s
from .study import c

SOURCE = "9bf5e29254a26e7d838831cf220cbc49875b4806ad32005bb5932a6dbe7072b2"
SOURCE_PATH = Path.home() / ".cache/equisymbol/counter-check/lawson.jpg"
AMOUNTS = {"tax": "1,387", "total": "13,000", "cash": None, "change": "0"}
WINDOW = {
    "tax": (978, 851, 1102, 910),
    "total": (937, 687, 1082, 741),
    "change": (1060, 796, 1095, 843),
}
PAYMENT = (945, 742, 1088, 795)


def inside(box, area):
    if box is None:
        return False
    x, y, r, b = box
    u, v, p, q = area
    return 2 * u <= x + r < 2 * p and 2 * v <= y + b < 2 * q


def exposed(box):
    if box is None:
        return False
    x, y, r, b = box
    return 160 <= x < r <= 1160 and 452 <= y < b <= 932


def observation(name, value, status, box):
    if name not in AMOUNTS:
        hit = None
    elif name == "cash":
        hit = status == "absent"
    else:
        hit = status == "complete" and value == AMOUNTS[name]
    return dict(
        exact=hit,
        right_place=inside(box, WINDOW[name]) if name in WINDOW else None,
        payment=inside(box, PAYMENT) if name == "total" else None,
    )


def verify(table, folder, result, page, mode):
    import numpy as np
    from PIL import Image
    from equisymbol.visible_reply import Carrier
    from equisymbol.visual_dialogue import ink

    assert result["condition"] == mode and result["size"] == [1274, 1522]
    assert result["rgb"] == ink.visual_hash(page)
    assert [f["name"] for f in result["fields"]] == [
        "subtotal",
        "tax",
        "total",
        "cash",
        "change",
    ]
    assert all(Path(f).name == f for f in result["files"])
    c.verify({folder / f: h for f, h in result["files"].items()})
    seen = set()
    observations = {}
    release = {}
    for row in result["fields"]:
        label = row["name"]
        site = row["site"]
        assert 0 <= site <= len(result["boxes"])
        box = result["boxes"][site - 1] if site else None
        value = row["value"]
        status = row["status"]
        assert status == (
            "absent"
            if not site
            else "complete"
            if row["answer"] and row["witness"]
            else "incomplete"
        )
        if not site:
            assert value == "?" and row["answer"] and not row["witness"]
        if not row["answer"]:
            assert value is None
        safe = exposed(box) or not site
        hashes = {}
        for key in ("answer", "witness"):
            f = row[key]
            if not f:
                continue
            assert f == label + ("-source" if key == "witness" else "") + ".eqg"
            assert result["packets"][f] == result["files"][f]
            seen.add(f)
            packet = Carrier.receive(table, (folder / f).read_bytes())
            assert not packet.corrections
            image = f[:-4] + ".png"
            if key == "witness":
                assert site and len(packet.ink) == 1
                crop = page.crop(tuple(box))
                np.testing.assert_array_equal(
                    packet.ink.cells[0].pixels(), np.asarray(crop.convert("RGBA"))
                )
                expected = crop
            else:
                assert "".join(packet.characters) == value
                expected = ink.compose(packet.ink)
            with Image.open(folder / image) as im:
                np.testing.assert_array_equal(
                    im.convert("RGB"), expected.convert("RGB")
                )
            for path in (f, image):
                hashes[path] = result["files"][path]
                if safe:
                    release[s.A / "lawson" / mode / path] = (folder / path).read_bytes()
        observations[label] = dict(
            **observation(label, value, status, box),
            status=status,
            box=box,
            site=site,
            value=value if safe else None,
            public_marks=safe,
            hashes=hashes,
        )
    assert seen == set(result["packets"])
    assert set(result["files"]) == seen | {p[:-4] + ".png" for p in seen}
    return observations, release


def main(recount, protocol):
    t = s.begin("demo")
    r, b = s.read("recount", recount)
    assert r["verified"]
    plan = s.A / "photograph.md"
    c.check(plan, protocol)
    c.check(SOURCE_PATH, SOURCE)
    assert SOURCE in plan.read_text()
    from equisymbol.visual_dialogue import receipts, transfer_amounts as reader
    from radial.ilm.tokens import lexicon

    b.update(
        s.bind(
            plan,
            s.R / "demo.py",
            c.M / "transfer_amounts.py",
            "equisymbol/read_receipt.py",
            "equisymbol/read_amounts.py",
            "equisymbol/visible_reply.py",
            c.M / "exchange.py",
            c.M / "reading.py",
            "radial/stream_folio.py",
            "radial/ilm/tokens.py",
        )
    )
    table = lexicon()
    page = reader.photo(SOURCE_PATH.read_bytes())
    assert page.size == (1274, 1522)
    saved = {}
    runs = {}
    folder = Path("models/glyph-stream/amount-reader")
    original = c.read(s.old.address("recount"), s.RECOUNT)["bindings"]
    d = Path(mkdtemp(dir=s.W, prefix="lawson."))
    for mode in ("joint", *s.PUBLIC_KEYS):
        out = Path(d) / mode
        if mode == "joint":
            key = "amounts"
            option = "--condition"
            refs = {k: folder / (k + ".safetensors") for k in receipts.weights(mode)}
        else:
            key = "receipt"
            option = "--mode"
            refs = reader.sources(s.D, folder / "detector.safetensors", mode)
        pins = {
            k: (b if str(path) in b else original)[str(path)]
            for k, path in refs.items()
        }
        c.verify({path: pins[k] for k, path in refs.items()})
        b.update(c.pins(list(refs.values())))
        cmd = [
            sys.executable,
            "-m",
            "equisymbol.read_" + key,
            str(SOURCE_PATH),
            option,
            mode,
            "--out",
            str(out),
        ]
        start = monotonic()
        run = subprocess.run(cmd, check=True, capture_output=True, timeout=180)
        elapsed = monotonic() - start
        record = c.read(out / "reply.json")
        assert pins == record["weights"] and json.loads(run.stdout) == record["fields"]
        fields, assets = verify(table, out, record, page, mode)
        saved.update(assets)
        runs[mode] = dict(
            fields=fields,
            parameters=record["parameters"],
            weights=pins,
            manifest=c.sha(out / "reply.json"),
            response=c.digest(run.stdout),
            wall_s=elapsed,
        )

    c.check(SOURCE_PATH, SOURCE)
    for path, payload in saved.items():
        if path.exists():
            c.check(path, c.digest(payload))
        else:
            c.install(path, lambda f: f.write(payload))
        path.chmod(0o644)
    b.update(c.pins(saved))
    s.publish(
        "demo",
        t,
        b,
        source=SOURCE,
        protocol=protocol,
        recount=recount,
        expected=AMOUNTS,
        areas=WINDOW,
        payment=PAYMENT,
        runs=runs,
        public_files=len(saved),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
