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
from . import check as s

SMALL = Path("reading-lab-files.txt")
DRIVER = s.R / "visit.py"
OLD = Path("research/reading_desk/operate.py")
CORE = Path("research/answer_region/visit.py")
RECEIPT = c.BASE / "detector-transfer/demo.json"
PHOTO = Path.home() / ".cache/equisymbol/counter-check/lawson.jpg"
TEST = s.A / "browser.json"
EXAMPLES = s.A / "examples"


def install(where):
    paths = list_files(SMALL.read_text())
    forbidden = [DRIVER, CORE, OLD, s.T / "product.json", s.OUT, RECEIPT]
    assert not set(paths) & set(forbidden)
    assert all(
        p in paths
        for p in [
            SMALL,
            Path("equisymbol/coupled.py"),
            Path("equisymbol/reading_lab.py"),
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


def verify(result, reference, demo, folder):
    for name, key in [
        ("station", "en-K"),
        ("stream", "en-K"),
        ("mobile", "zh-K"),
        ("disagreement", "en-C"),
    ]:
        q = result[name]
        truth = reference[key]
        public = {"mobile": "station-zh", "disagreement": "street"}.get(name, name)
        # The camera hashes the original Boolean array. The browser hashes
        # its PNG. Require both identities, including shape and occupied area.
        with Image.open(folder / (public + "-mask.png")) as mask:
            assert mask.mode == "L" and [mask.height, mask.width] == truth["shape"]
            counts = mask.histogram()
            assert sum(counts[1:255]) == 0 and counts[255] == q["area"]
            visual = c.digest(mask.point([0] * 255 + [1]).tobytes())
        assert (q["word"], q["source"], visual, q["box"], q["area"]) == (
            truth["crop"],
            truth["source"],
            truth["mask"],
            truth["bounds"],
            truth["area"],
        )
        assert (
            q["answer"]["text"] == truth["answer"]["text"]
            and q["answer"]["stop"] == truth["stopped"]
        )
        for part, pin in [
            ("mask.png", q["mask"]),
            ("word.eqg", q["word"]),
            ("answer.eqg", truth["response"]),
        ]:
            c.check(folder / (public + "-" + part), pin)
    with Image.open(folder / "station-word.png") as im, Image.open(
        folder / "word-again-page.png"
    ) as page:
        assert (
            page.size == im.size
            and im.convert("RGBA").tobytes() == page.convert("RGBA").tobytes()
        )
    price = result["receipt"]
    expected = demo["runs"]["joint"]["fields"]
    assert set(price["checked"]) == set(expected) and demo["source"] == c.sha(PHOTO)
    packet_count = 0
    for field, v in price["checked"].items():
        prior = expected[field]
        assert all(prior[k] == v[k] for k in ("site", "status", "box"))
        files = prior["hashes"]
        for kind, piece in (("witness", "-source"), ("answer", "")):
            prefix = field + piece
            if prefix + ".eqg" not in files:
                assert kind not in v["packets"]
                continue
            assert files[prefix + ".eqg"] == v["packets"][kind]
            for suffix in (".eqg", ".png"):
                c.check(
                    folder / "private" / (field + "-" + kind + suffix),
                    files[prefix + suffix],
                )
            packet_count += 1
    return dict(marks=packet_count, receipts=5, public=4, crop_as_page=True)


def main(verified, stub, counter):
    t = c.start()
    assert not TEST.exists() and not EXAMPLES.exists()
    report = c.read(s.A / "verify.json", verified)
    assert report["verified"] and report["counts"]["equal_after_json"] == 24
    original = c.read(s.OUT, report["same"])
    plan, images = s.example.acquire(s.IMAGES)
    table = c.read(s.prior.A / "pages.json", s.PAGES)["cases"]["ask"]
    prompts = dict(water=table["water"], observe=table["observe"])
    prompts.update(
        {
            q["key"]: q["ask"]
            for q in plan["examples"]
            if q["key"] in ("en-K", "zh-K", "en-C")
        }
    )
    c.check(SMALL, stub)
    demo = c.read(RECEIPT, counter)
    c.check(PHOTO, demo["source"])
    b = report["bindings"] | {
        str(s.A / "verify.json"): verified,
        str(RECEIPT): counter,
        str(SMALL): stub,
    }
    b.update(
        c.pins(
            [
                s.R / "browser.py",
                DRIVER,
                OLD,
                CORE,
                Path("research/sightline/checkout.py"),
            ]
        )
    )
    c.verify(b)
    root = c.HOME / "coupled-reading"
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
            timeout=6400,
            check=True,
        )
        final = machine.sample(0)
    results = c.read(trace / "output.json")
    assert results["port_closed"] and results["peak_allocated"] <= s.prior.BUDGET
    parity = verify(results, original["measurements"]["items"], demo, trace)
    c.verify(inventory["files"])
    # The register and images from the external receipt remain local.
    private = results.pop("receipt")
    files = {}
    for f in sorted(trace.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(trace)
        if rel.parts[0] == "private" or f.name in {"output.json", "prompts.json"}:
            continue
        assert f.suffix in {".eqg", ".png"}
        dest = EXAMPLES / rel
        c.install(dest, lambda stream: stream.write(f.read_bytes()))
        dest.chmod(0o644)
        files[str(dest)] = c.sha(f)
    c.verify(files)
    c.verify(b)
    log = dict(
        stage="browser",
        bindings=b,
        installation=inventory,
        model=report["same"],
        results=results,
        receipt_address=c.digest(c.orjson.dumps(private)),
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
