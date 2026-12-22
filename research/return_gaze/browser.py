"""Independent checks on the downloadable marks from a sparse offline installation."""

from pathlib import Path
import os
import sys
import subprocess
import tempfile
from datetime import datetime, timezone
from PIL import Image

from research.visual_dialogue import common as c
from research.sightline.checkout import list_files, run as setup
from research.follow_ink import machine
from types import SimpleNamespace
from research.printed_address import product as example
from research.reading_desk.study import BUDGET

s = SimpleNamespace(
    R=Path("research/return_gaze"),
    A=c.BASE / "return-gaze",
    T=c.BASE / "printed-address",
    REREAD=c.BASE / "glyph-reentry",
)

SMALL = Path("visual-desk-files.txt")
DRIVER = s.R / "visit.py"
OLD = Path("research/reading_desk/operate.py")
CORE = Path("research/answer_region/visit.py")
EARLIER = Path("research/coupled_reading/visit.py")
TEST = s.A / "browser.json"
EXAMPLES = s.A / "examples"


def install(where):
    paths = list_files(SMALL.read_text())
    forbidden = [
        DRIVER,
        CORE,
        OLD,
        s.T / "product.json",
        s.REREAD / "product.json",
        s.T / "examples.json",
        EARLIER,
    ]
    assert not set(paths) & set(forbidden)
    assert all(
        p in paths
        for p in [
            SMALL,
            Path("equisymbol/coupled.py"),
            Path("equisymbol/reading_lab.py"),
            Path("equisymbol/visual_desk.py"),
            Path("equisymbol/desk_ui/look.js"),
            Path("equisymbol/desk_ui/look.css"),
            s.T / "sources/station.jpg",
        ]
    )
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    names = list(map(str, paths))
    listing = subprocess.check_output(
        ["git", "ls-tree", "-r", head, "--", *names], text=True
    )
    checked = {
        file: desc.split()[2]
        for line in listing.splitlines()
        for desc, file in [line.split("\t", 1)]
    }
    assert set(checked) == set(names)
    assert [checked[p] for p in names] == subprocess.check_output(
        ["git", "hash-object", "--", *names], text=True
    ).splitlines()
    for path in paths:
        assert not path.is_symlink() and path.is_file()
        dest = where / path
        dest.parent.mkdir(exist_ok=True, parents=True)
        os.link(path, dest)
    return dict(
        revision=head,
        count=len(paths),
        bytes=sum(p.stat().st_size for p in paths),
        files=c.pins(paths),
    )


def verify(result, prior, repeat, folder):
    assert set(result["items"]) == {"en-K", "en-C", "en-D", "zh-C", "zh-E", "mercer"}
    checked = 0
    for name, q in [*result["items"].items(), ("stream", result["stream"])]:
        key = name if name != "stream" else "en-K"
        old = prior["items"][key]
        new = repeat["items"][key]
        assert q["source"] == old["source"] == new["source"]
        assert q["optics"]["alternatives"] == new["alternatives"]
        assert q["optics"]["used_query"] and q["optics"]["search"] == "combined"
        actual = q["answer"]
        expect = old["reply"]
        assert (actual["raw"], actual["hash"], actual["stop"], actual["text"]) == (
            expect["raw"],
            expect["visible"],
            expect["stop"],
            expect["text"],
        )
        for p, item, snapshot, trunk, stem in [
            ("word", old, prior, s.T, "word"),
            ("returned", new, repeat, s.REREAD, "word"),
            ("answer", old, prior, s.T, "answer"),
        ]:
            if p != "answer":
                assert q[p]["box"] == item["box"] and q[p]["mark"] == item["mark"]
            for ext in [".eqg", ".png"]:
                c.check(
                    folder / (name + "-" + p + ext),
                    snapshot["files"][str(trunk / "examples" / key / (stem + ext))],
                )
                checked += 1
        with Image.open(folder / (name + "-mask.png")) as mask:
            assert mask.mode == "L"
            hist = mask.histogram()
            assert sum(hist[1:255]) == 0 and hist[255] == q["area"]
        c.check(folder / (name + "-mask.png"), q["mask"])
    directory = s.REREAD / "examples/mercer/named"
    r = result["search"]
    assert r["optics"]["search"] == "reply"
    for field in ("mark", "box"):
        assert r["returned"][field] == repeat["items"]["mercer"]["named"][field]
    for ext in [".eqg", ".png"]:
        c.check(
            folder / ("search-returned" + ext),
            repeat["files"][str(directory / ("word" + ext))],
        )
        checked += 1
    with Image.open(folder / "mercer-returned.png") as im, Image.open(
        folder / "again-page.png"
    ) as page:
        assert (
            page.size == im.size
            and im.convert("RGBA").tobytes() == page.convert("RGBA").tobytes()
        )
    assert (folder / "question.eqg").read_bytes() == (
        c.check(
            c.BASE / "coupled-reading/examples/question.eqg",
            "0bb0bc4cbd15fc1119b466f4ee602c9fca097d324a0f87fc9d4eeb298c302d24",
        )
    ).read_bytes()
    assert result["plain"]["route"]["sight"] and result["plain"]["receipt"][
        "packet"
    ] == c.sha(folder / "plain.eqg")
    return dict(
        originals=6,
        files=checked,
        query_stream=True,
        crop_as_page=True,
        direct=True,
        plain=True,
    )


def main(protocol, product, previous):
    t = c.start()
    assert not TEST.exists() and not EXAMPLES.exists()
    b = {
        str(s.A / "protocol.md"): protocol,
        str(s.T / "product.json"): previous,
        str(
            c.BASE / "coupled-reading/examples/question.eqg"
        ): "0bb0bc4cbd15fc1119b466f4ee602c9fca097d324a0f87fc9d4eeb298c302d24",
        str(s.REREAD / "product.json"): product,
    }
    c.verify(b)
    new = c.read(s.REREAD / "product.json", product)
    prior = c.read(s.T / "product.json", previous)
    assert new["previous"] == previous
    b.update(
        c.pins(
            [
                DRIVER,
                OLD,
                CORE,
                EARLIER,
                SMALL,
                s.R / "browser.py",
                Path("research/sightline/checkout.py"),
                Path("research/printed_address/product.py"),
                Path("research/visual_dialogue/common.py"),
                Path("research/follow_ink/machine.py"),
            ]
        )
    )
    b.update(new["files"])
    b.update(prior["files"])
    b.update({str(s.T / "examples.json"): prior["examples"]})
    c.verify(b)
    plan, images = example.acquire(prior["examples"])
    prompts = {
        x["key"]: x["ask"]
        for x in plan["examples"]
        if x["key"] in ("en-K", "en-C", "en-D", "zh-K", "zh-C", "zh-E", "mercer")
    }
    b.update(c.pins(list(images.values())))
    root = c.HOME / "return-gaze"
    root.mkdir(exist_ok=True, mode=0o700)
    trace = root / datetime.now(timezone.utc).strftime("%Y-%m-%d-%H%M%S")
    trace.mkdir(mode=0o700)
    trace = trace.resolve()
    c.save(trace / "prompts.json", prompts)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        package = Path(tmp).resolve()
        inventory = install(package)
        for src, name in (
            (DRIVER, "visit.py"),
            (EARLIER, "earlier.py"),
            (OLD, "previous_desk.py"),
            (CORE, "inspection_visit.py"),
        ):
            os.link(src, package / name)
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for key in ("EQUISYMBOL_ILM_ROOT", "PYTHONPATH"):
            env.pop(key, None)
        first = machine.sample(0)
        inventory["setup"] = setup(package, "equisymbol.setup_sightline")
        assert inventory["setup"]["result"]["alphabet"] == "linked"
        subprocess.run(
            [sys.executable, "-u", "visit.py", str(trace)],
            cwd=package,
            env=env,
            timeout=2000,
            check=True,
        )
        final = machine.sample(0)
    results = c.read(trace / "output.json")
    assert results["port_closed"] and results["peak_allocated"] <= BUDGET
    parity = verify(results, prior, new, trace)
    c.verify(inventory["files"])
    files = {}
    for f in sorted(trace.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(trace)
        if rel.parts[0] == "private" or f.name in {"output.json", "prompts.json"}:
            continue
        assert f.suffix in {".eqg", ".png", ".json"}
        dest = EXAMPLES / rel
        c.install(dest, lambda stream: stream.write(f.read_bytes()))
        dest.chmod(0o644)
        files[str(dest)] = c.sha(f)
    c.verify(files)
    c.verify(b)
    log = dict(
        stage="browser",
        earlier=dict(
            report="03af5b2ca004899173e6278308cfead471b0765f2b606dc47d3d157160a90e2d",
            failure="Historical station question packet was saved by the desk comparison, not by the first locator.",
        ),
        bindings=b,
        installation=inventory,
        product=product,
        initial=previous,
        results=results,
        record=c.sha(trace / "output.json"),
        parity=parity,
        checked=True,
        files=files,
        board=[first, final],
        whole_board_j=machine.consumed(first, final),
        cost=c.cost(t),
    )
    print("browser", c.save(TEST, log), results["parameters"], parity, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
