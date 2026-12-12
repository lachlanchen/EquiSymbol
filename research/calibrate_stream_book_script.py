"""Stage a gated layout check without labels beyond earlier control roles."""

import time
from pathlib import Path
from dataclasses import asdict
from research.check_stream_folio_gate import (
    pages,
    cpu,
    receipt,
    ROOT,
    TEMP,
    sha,
    write,
    sensor,
    load_rows,
    sources,
    acquire,
)
from research.prepare_stream_axis_pages import PAGES, INDEX, checked, draw, fitz, source
from research.calibrate_stream_read_direction import earlier, qualify
from research.check_stream_ancient_camera import load, BASE, OPTICS
from radial.stream_column_vote import Route

PLAN = "dc183689553af864cc26d85c8064cbeec642ca448c33f3a37f1fb7aeb741aaca"
LAST = "25b59f7be4fe53ec254543a827cbe289418a0d7d84b344e3a1c2fcd35037eab8"
DEV = ROOT / "han-choice.json"
LIMITS = tuple(i / 100 for i in range(40, 91, 5))


def fixtures():
    prior, _, _, _ = earlier()
    (miss,) = prior["result"]["unexpected"]
    old = sources()[miss["domain"]][miss["ordinal"]]
    assert old["png"] == miss["sha"]
    yield miss["sha"], acquire(old).convert("RGB")
    second = checked(ROOT / "axis-result.json", LAST)
    (error,) = [
        r
        for r in load_rows(TEMP / "axis.jsonl.gz", second["rows"])
        if not r["positive"] and r["eligible"]
    ]
    idx = checked(INDEX, second["index"])
    item = checked(PAGES, idx["private"])[error["ordinal"]]
    with fitz.open(source(item["book"])) as book:
        page = draw(book, item["page"])
        assert item["raster"] == error["sha"]
        yield item["raster"], page.convert("RGB")


def inputs():
    for meta, image in pages("dev"):
        if meta["positive"]:
            yield dict(image=meta["sha"], target=True), image
    for digest, image in fixtures():
        yield dict(image=digest, target=False), image


def setup(reader):
    columns = sensor()
    columns.reader = reader
    level, direction = qualify(checked(ROOT / "axis-result.json", LAST)["choice"])
    return Route(columns, level=level, direction=direction)


def decide(rows):
    results = []
    n = sum(int(x["target"]) for x in rows)
    if n != 24 or len(rows) != 26:
        raise ValueError("Incomplete development panel")
    for threshold in LIMITS:
        ok = [r for r in rows if r["ideographs"] is not None and r["ideographs"] >= threshold * 48]
        pos = sum(r["target"] for r in ok)
        results.append(dict(threshold=threshold, accepted=pos, errors=len(ok) - pos))
    winner = next((r for r in reversed(results) if r["accepted"] >= 20 and r["errors"] == 0), None)
    return dict(trials=results, winner=winner)


def bindings():
    if sha(ROOT / "glyphs.md") != PLAN:
        raise ValueError("Unexpected change of plan")
    return {
        str(p): sha(p)
        for p in (
            Path(__file__).relative_to(Path.cwd()),
            Path("radial/stream_column_vote.py"),
            ROOT / "glyphs.md",
        )
    }


def checked_choice(pin):
    card = checked(DEV, pin)
    if (
        card["bindings"] != bindings()
        or decide(card["rows"]) != card["choice"]
        or card["choice"]["winner"] is None
        or (card["base"], card["optics"], card["previous"]) != (BASE, OPTICS, LAST)
    ):
        raise ValueError("Changed or failed eligibility")
    return card["choice"]["winner"]["threshold"]


def calibrate():
    t = time.perf_counter()
    cg = cpu()
    if DEV.exists():
        raise FileExistsError(DEV)
    files = bindings()
    agent = load()
    report = []
    try:
        rt = setup(agent.model.camera.reader)
        for meta, img in inputs():
            result, marks = rt.survey(img)
            report.append(dict(**meta, **asdict(result)))
    finally:
        agent.close()
    choice = decide(report)
    assert files == bindings()
    write(
        DEV,
        dict(
            choice=choice,
            previous=LAST,
            base=BASE,
            optics=OPTICS,
            bindings=files,
            rows=report,
            resources=receipt(cg, t),
        ),
    )
    print(sha(DEV), choice["winner"], [x["ideographs"] for x in report])


if __name__ == "__main__":
    calibrate()
