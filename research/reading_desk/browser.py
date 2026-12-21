"""Check the installed reader using only questions about the public pages."""

from io import BytesIO
from PIL import Image
from equisymbol.visual_dialogue import ink, reading
from radial.stream_folio import Glyph
from . import pages
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory

from research.follow_ink import machine
from research.visual_dialogue import common as c
from research.sightline.checkout import list_files, run as install_module
from . import study as s


SMALL = Path("reading-desk-files.txt")
DRIVER = s.R / "operate.py"
VISITOR = Path("research/answer_region/visit.py")
FILES = s.A / "examples"
CHECKS = [
    c.BASE / x
    for x in (
        "answer-region/inspection.json",
        "local-illustrations/install.json",
        "temporary-letters/recount.json",
    )
]


def checkout(folder):
    paths = list_files(SMALL.read_text())
    if (
        not {
            SMALL,
            Path("equisymbol/reading_desk.py"),
            Path("models/glyph-stream/visible-subject/point.safetensors"),
            Path("models/glyph-stream/answer-region/response.safetensors"),
        }.issubset(paths)
        or DRIVER in paths
        or VISITOR in paths
    ):
        raise ValueError("Incomplete installation")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    listing = subprocess.check_output(
        ["git", "ls-tree", "-r", head, "--", *map(str, paths)], text=True
    )
    tree = {
        file: info.split()[2]
        for line in listing.splitlines()
        for info, file in [line.split("\t", 1)]
    }
    names = list(map(str, paths))
    assert set(tree) == set(names)
    local = subprocess.check_output(
        ["git", "hash-object", "--", *names], text=True
    ).splitlines()
    if [tree[name] for name in names] != local:
        raise ValueError("Different repository contents")
    for src in paths:
        if src.is_symlink() or not src.is_file():
            raise ValueError("Unexpected file type")
        dest = folder / src
        dest.parent.mkdir(exist_ok=True, parents=True)
        os.link(src, dest)
    return dict(
        revision=head,
        files=c.pins(paths),
        bytes=sum(x.stat().st_size for x in paths),
        count=len(paths),
    )


def verify_table(record):
    query = record["table"]["first"]
    fresh = record["table"]["fresh"]
    q0, q1, q2 = pages.ASK["table"]
    assert (query["text_in"], fresh["text_in"]) == (q0, q2)
    assert query["opened"] and query["route"]["document"]
    assert fresh["route"]["document"] and not fresh["opened"]
    width = query["memory"]["page"]
    assert width > 0 and fresh["reused"] == width and fresh["memory"]["page"] == width
    follow = record["table"].get("follow")
    assert bool(follow) == query["next_turn"]
    if follow:
        assert (
            follow["text_in"] == q1
            and follow["route"]["follow"]
            and follow["reused"] > width
        )
    assert set(record["extra"]) == {"tokens", "glyphs"}
    return {
        k: all(
            r[field] == query[field]
            for field in ("raw", "decisions", "receipt", "question_png")
        )
        for k, r in record["extra"].items()
    }


def check_crops(ledgers, record, folder):
    """Score only after all deliveries. Check the exact unaltered source rectangle too."""
    stats = {}
    actual = record["parcel"]
    assert set(actual) == {v["name"] for v in ledgers}
    for item in ledgers:
        name = item["name"]
        with Image.open(s.A / (name + ".png")) as picture:
            image = picture.convert("RGB")
        assert len(actual[name]) == 4
        rows = []
        for j, event in enumerate(actual[name]):
            i = j // 2
            assert event["visual"] == bool(j % 2)
            assert event["question"] == item["queries"][i]
            target = item["expected"][i]
            box = item["boxes"][target]
            meta = event["record"]
            out = meta["output"]
            site = out["box"]
            payload = (folder / event["key"] / "answer.eqg").read_bytes()
            assert c.digest(payload) == out["eqg"]
            answer = reading.opaque(payload)
            hit = box in meta["sites"]
            right = False
            if site is not None:
                rectangle = image.crop(site)
                assert site in meta["sites"] and out["stop"] == "complete"
                assert answer.cells == (Glyph.from_image(rectangle),)
                raw = (folder / event["key"] / "answer.png").read_bytes()
                assert c.digest(raw) == out["png"]
                with Image.open(BytesIO(raw)) as cut:
                    assert Glyph.from_image(cut) == answer.cells[0]
                right = bool(
                    box == site
                    and ink.visual_hash(rectangle) == item["crop_rgb"][target]
                )
            else:
                assert out["stop"] == "abstain" and not len(answer)
            rows.append(
                dict(
                    key=event["key"],
                    query=i,
                    visual=event["visual"],
                    target=box,
                    detected=hit,
                    box=site,
                    hash=answer.fingerprint,
                    complete=site is not None,
                    exact=right,
                )
            )
        stats[name] = rows
    totals = {}
    for lang in ("en", "zh"):
        left, right = (stats[f"parcel-{lang}-{i}"] for i in (0, 1))
        for kind in ("typed", "print"):
            which = kind == "print"
            a = [r for r in left + right if r["visual"] == which]
            assert len(a) == 4
            totals[lang + "-" + kind] = dict(
                detected=sum(r["detected"] for r in a),
                complete=sum(r["complete"] for r in a),
                exact=sum(r["exact"] for r in a),
                correct_both_layouts=sum(
                    r["exact"] and t["exact"]
                    for r, t in zip(left, right, strict=True)
                    if r["visual"] == which
                ),
            )
    return dict(rows=stats, summary=totals)


def main(verification_pin, demo_pin, manifest_pin, inspection, install, marks):
    start, b = s.begin("browser", True)
    if FILES.exists():
        raise FileExistsError(FILES)
    _, base = s.signed("verification", verification_pin)
    proof = dict(zip(map(str, CHECKS), [inspection, install, marks], strict=True))
    proof[str(SMALL)] = manifest_pin
    c.verify(proof)
    cases = pages.reproduce(demo_pin)
    inputs = dict(
        ask=cases["ask"],
        ledgers=[dict(name=x["name"], queries=x["queries"]) for x in cases["rows"]],
    )
    bindings = (
        b
        | base
        | proof
        | c.pins(
            [
                s.R / "browser.py",
                s.R / "pages.py",
                DRIVER,
                VISITOR,
                pages.EDITION,
                "research/sightline/checkout.py",
                "research/follow_ink/machine.py",
                "research/visual_dialogue/common.py",
                *pages.PAGES.values(),
            ]
        )
    )
    s.W.mkdir(parents=True, mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=s.W) as d:
        temp = Path(d).resolve()
        root, trace = temp / "package", temp / "record"
        trace.mkdir(mode=0o700)
        checkout_info = checkout(root)
        c.save(trace / "prompts.json", inputs)
        os.link(DRIVER, root / "operate.py")
        os.link(VISITOR, root / "inspection_visit.py")
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for k in ("PYTHONPATH", "EQUISYMBOL_ILM_ROOT"):
            env.pop(k, None)
        first = machine.sample(0)
        # Follow the published setup. The text alphabet lives in the verified
        # snapshot and must be linked inside this new checkout before first use.
        setup = install_module(root, "equisymbol.setup_sightline")
        if setup["result"]["alphabet"] != "linked":
            raise ValueError("The isolated package did not install its tokenizer")
        checkout_info["setup"] = setup
        subprocess.run(
            [sys.executable, "-u", "operate.py", str(trace)],
            cwd=root,
            env=env,
            timeout=6500,
            check=True,
        )
        end = machine.sample(0)
        record = c.read(trace / "output.json")
        if record["peak_allocated"] > s.BUDGET or not record["port_closed"]:
            raise RuntimeError("Resource limit")
        same = verify_table(record)
        grades = check_crops(cases["rows"], record, trace)
        published = {}
        for path in sorted(trace.rglob("*")):
            if path.is_dir() or path.name in ("prompts.json", "output.json"):
                continue
            if path.suffix not in (".eqg", ".png") and path.name != "question.json":
                raise ValueError("Unexpected example")
            dest = FILES / path.relative_to(trace)
            published[str(dest)] = c.install(dest, lambda f: f.write(path.read_bytes()))
            dest.chmod(0o644)
    c.verify(bindings)
    c.verify(checkout_info["files"])
    c.verify(published)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    s.publish(
        "browser",
        start,
        bindings,
        checkout=checkout_info,
        measurements=record,
        independent_packet_parity=same,
        parcels=grades,
        files=published,
        board=[first, end],
        whole_board_j=machine.consumed(first, end),
        child_cpu_s=child.ru_utime + child.ru_stime,
    )
    print("browser checks", same, grades["summary"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
