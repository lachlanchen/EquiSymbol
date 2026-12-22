"""Compare the installed outputs only after all standalone calls have closed."""

from __future__ import annotations
from collections import Counter
from statistics import median
import sys
from zipfile import ZipFile
from PIL import Image
from equisymbol.visual_dialogue import reading, ink, exchange
from research.printed_address import source as public
from . import study as s
from .study import c

RETAIN = ("answer.eqg", "answer.png", "evidence.eqg", "evidence.png", "request.png")
DEMO = s.A / "examples"


def compare(info, a, d):
    y = info["trace"]
    choice = d["arms"]["combined"]
    return dict(
        source=y["source"] == d["rgb"] == a["rgb"],
        overview=y["view"] == d["view"] == a["view"] and y["grid"] == a["grid"],
        request=y["request"] == a["print"],
        packet=y["packet"] == d["answer"] == a["packet"],
        stop=info["stop"] == a["record"]["stop"],
        full=info["answer"] == a["record"],
        observation=y["first"] == a["first"],
        map=y["distribution"] == c.digest(bytes.fromhex(a["logits"]["distribution"])),
        answer_strip=y["answer_strip"] == d["cue"]["answer"]["sha"],
        sites=y["sites"] == d["sites"],
        selected=y["choice"] == choice["choice"] and y["box"] == choice["box"],
        map_alone=y["map_only"]["choice"] == d["arms"]["map"]["choice"],
        evidence=y["glyph"] == choice["glyph"],
    )


def verify(job, pic=None):
    folder = s.W / "replay" / "output" / job["path"]
    info = c.read(folder / "reply.json", job["manifest"])
    hashes = info["files"]
    for name, pin in hashes.items():
        c.check(folder / name, pin)
    shown = reading.opaque((folder / "answer.eqg").read_bytes())
    assert exchange.preview(shown) == (folder / "answer.png").read_bytes()
    if pic is None:
        return folder, info
    y = info["trace"]
    assert y["packet"] == hashes["answer.eqg"] and y["source"] == ink.visual_hash(pic)
    assert (
        list(pic.size) == y["size"]
        and Image.open(folder / "page.png").convert("RGB").tobytes()
        == pic.convert("RGB").tobytes()
    )
    assert y["request"] == ink.visual_hash(Image.open(folder / "request.png"))
    region = pic.crop(y["box"]).convert("RGBA")
    crop = reading.opaque((folder / "evidence.eqg").read_bytes())
    assert len(crop) == 1 and crop.cells[0].digest == y["glyph"]
    assert (
        crop.cells[0].rgba
        == region.tobytes()
        == Image.open(folder / "evidence.png").convert("RGBA").tobytes()
    )
    assert crop.cells[0].original().size == region.size
    return folder, info


def copy(src, dest):
    if dest.exists():
        c.check(dest, c.sha(src))
    else:
        c.install(dest, lambda stream: stream.write(src.read_bytes()))
    dest.chmod(0o644)
    return c.sha(dest)


def photos(job, docs, paths):
    rows = {}
    files = {}
    times = []
    for case in docs["examples"]:
        k = case["key"]
        raw = paths[case["image"]].read_bytes()
        dest, info = verify(job[k], s.source.picture(raw)[0])
        for name in RETAIN:
            path = DEMO / k / name
            files[str(path)] = copy(dest / name, path)
        y = info["trace"]
        answer = info["text"]
        ok = bool(
            info["stop"] in c.STOP
            and answer
            and public.text(answer) == public.text(case["target"])
        )
        rows[k] = case | dict(
            source_sha256=c.digest(raw),
            text=answer,
            stop=info["stop"],
            equal=ok,
            complete=info["complete"],
            seconds=job[k]["seconds"],
            changed=y["changed"],
            box=y["box"],
            without_reply=y["map_only"]["box"],
            glyph=y["glyph"],
            view=y["view"],
        )
        times.append(job[k]["seconds"])
    return dict(
        illustrations=rows,
        files=files,
        stopped=sum(t["complete"] for t in rows.values()),
        correct=sum(t["equal"] for t in rows.values()),
        changes=sum(t["changed"] for t in rows.values()),
        warm_median_s=median(times),
        all_photos_s=sum(times),
    )


def check(seal):
    t = s.start("check", False)
    raw, b = s.load("replay", seal)
    b |= c.pins([s.R / "check.py", s.demo.s.R / "source.py"])
    rec = s.ledger("replay", raw["ledger"])
    rows, keep, issued, release, plan, pics, bb = s.cohort(*raw["dependencies"])
    assert bb.items() <= b.items()
    official = s.collect(rows, keep, issued, release)
    all_match = Counter()
    result = {k: dict(count=0, failed=0) for k in ("en", "zh")}
    private = {}
    times = []
    with ZipFile(s.edition.original("test.zip")) as archive:
        for i, r in keep.items():
            job = rec["jobs"][f"private-{i:04d}"]
            pic = s.source.photo(archive, r)
            _, info = verify(job, pic)
            test = compare(info, *official[i])
            private[str(i)] = dict(tests=test, manifest=job["manifest"])
            all_match.update(test)
            group = result[r["language"]]
            group["count"] += 1
            group["failed"] += int(not all(test.values()))
            times.append(job["seconds"])
    match = c.save(s.W / "replay" / "comparison.json", private)
    parity = all(not g["failed"] and g["count"] == 16 for g in result.values())
    output = photos(rec["jobs"], plan, pics)
    probes = {}
    for name in ("ordinary", "pixels", "stream", "tokens", "again"):
        k = rec["jobs"][name]
        if name == "ordinary":
            page = None
        elif name == "again":
            a = reading.opaque((DEMO / "mercer" / "answer.eqg").read_bytes())
            if len(a) == 1:
                page = a.cells[0].original().convert("RGB")
            else:
                page = reading.take(a).picture().convert("RGB")
        else:
            page = s.source.picture(pics["mercer"].read_bytes())[0]
        _, data = verify(k, page)
        probes[name] = dict(
            text=data.get("text"),
            stop=data.get("stop"),
            seconds=k["seconds"],
            packet=data["files"]["answer.eqg"],
            answer=data["files"]["answer.png"],
            evidence=data["files"].get("evidence.eqg"),
            same_as_typed=data["files"]["answer.eqg"]
            == rec["jobs"]["mercer"]["answer"],
        )
    s.save(
        "check",
        t,
        b,
        replay=seal,
        comparison=match,
        parity=parity,
        checks=dict(all_match),
        groups=result,
        probes=probes,
        **output,
        cost_assessment=dict(
            first=times[0], median_rest=median(times[1:]), all_s=sum(times)
        ),
        reader=raw["package"],
        restore_s=raw["timing"]["restore_s"],
        parameters=raw["timing"]["about"]["parameters"],
    )


def display(seal):
    t = s.start("display", False)
    raw, b = s.load("browser", seal)
    ref, old = s.load("check", b[str(s.path("check"))])
    assert old.items() <= b.items()
    rec = s.ledger("browser", raw["ledger"])
    issued = s.ledger("replay", s.load("replay", ref["replay"])[0]["ledger"])
    directory = s.W / "browser" / "output"
    out = {}
    for k, v in rec["cases"].items():
        job = issued["jobs"][k]
        info = c.read(s.W / "replay" / "output" / k / "reply.json", job["manifest"])
        pins = info["files"]
        audit = dict(
            stop=v["stop"] == info["stop"],
            words=v["text"] == info["text"],
            source=v["page"] == info["trace"]["source"],
            question=v["question"] == pins["request.png"],
            box=v["box"] == info["trace"]["box"],
            marked=v["marked"] == pins["marked.png"],
        )
        for tag, field in (("writing", "answer"), ("source", "evidence")):
            for ext in ("eqg", "png"):
                name = k + "-" + tag + "." + ext
                audit[name] = (
                    v["files"][tag][ext]
                    == pins[field + "." + ext]
                    == rec["downloads"][name]
                    == c.sha(directory / name)
                )
        out[k] = dict(identical=all(audit.values()), tests=audit)
    ordinary = rec["plain"]["answer"] == issued["jobs"]["ordinary"]["answer"]
    passed = (
        all(x["identical"] for x in out.values()) and ordinary and rec["port_closed"]
    )
    pics = {}
    for k, h in rec["screens"].items():
        name = "screen-" + k + ".png"
        src = c.check(directory / name, h)
        target = s.A / "browser" / name
        pics[str(target)] = copy(src, target)
    s.save(
        "display",
        t,
        b,
        browser=seal,
        screens=pics,
        standalone=ordinary,
        passed=passed,
        comparisons=out,
        session=rec,
    )


if __name__ == "__main__":
    action, sha = sys.argv[1:]
    {"check": check, "display": display}[action](sha)
