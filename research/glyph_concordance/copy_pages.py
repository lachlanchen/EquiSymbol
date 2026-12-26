"""Write each source once. Questions are a separate set of independent turns."""

import sys
from time import monotonic
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from research.reading_field import study as device
from research.visual_dialogue import common as c, prepare, responses
from research.page_search import write as prior
from equisymbol.visual_dialogue import glyph_concordance as g, surface, ink_writer
from . import study as s


def manifest(cache):
    base = s.centered.read("rank", s.PANEL)
    record = s.base.read("rank", base["baseline"])
    rows = [r for r, w, _ in prior.indexed(record) if w["slot"] == 0]
    assert len(rows) == 320
    for kind in ("page", "question"):
        for i, row in enumerate(rows):
            assert row["pair"] == i
            for j in [-1] if kind == "page" else [0, 1]:
                slot = max(0, j)
                key = row["cases"][slot]
                t = cache.turns[key]
                assert row["ids"][slot] == t["id"]
                variant = t["variants"][prior.MODE]
                view = variant["planes"][int(j >= 0)]
                source = row["entry"] if j < 0 else row["asks"][j]
                assert view["rgb"] == source["rgb"]
                yield dict(
                    pair=i,
                    slot=j,
                    kind=kind,
                    source=view["rgb"],
                    n=view["n"],
                    library=row["library"],
                    limit=g.PAGE_LIMIT if j < 0 else g.QUESTION_LIMIT,
                    case=key,
                )


def chunks(records):
    """Separate papers and questions, with fixed-size archival boundaries."""
    for start in range(0, len(records), 32):
        jobs = records[start : start + 32]
        assert len(jobs) == 32 and jobs[0]["kind"] == jobs[-1]["kind"]
        group = []
        out = []
        for task in sorted(jobs, key=lambda r: r["n"]):
            if group and (
                len(group) == 8 or (len(group) + 1) * (task["n"] + 96) > 4096
            ):
                out.append(group)
                group = []
            group.append(task)
        out.append(group)
        yield start, out


def prompts(cache, tokenizer, calls):
    for task in calls:
        item = cache.turns[task["case"]]["variants"][prior.MODE]
        plane = cache.prompt(item).planes[int(task["slot"] >= 0)]
        assert plane.length == task["n"]
        yield g.query(tokenizer, plane)


def main(pin):
    t = s.begin("notes", True)
    assert pin == s.PANEL
    search = s.centered.read("rank", pin)
    paths = search["bindings"] | s.bind(
        s.centered.path("rank"),
        s.R / "copy_pages.py",
        c.R / "responses.py",
        c.M / "ink_writer.py",
        c.M / "surface.py",
        c.M / "prompt.py",
    )
    folder = s.NOTES
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(mode=0o700)
    counts = {k: Counter() for k in ("page", "question")}
    hashes = []
    gpu = {}
    with prepare.Planes("panel", s.old.REPLAY) as cache:
        jobs = list(manifest(cache))
        assert len(jobs) == 960
        with device.restore(s.old.FOLDER, gpu) as (net, proc):
            surface.partner()
            for start, groups in chunks(jobs):
                kind = groups[0][0]["kind"]
                begin = monotonic()
                with TemporaryDirectory(dir=folder) as temp:
                    root = Path(temp)
                    out = root / "marks"
                    out.mkdir()
                    items = []
                    seen = set()
                    with ZipFile(out / "glyphs.zip", "x") as z:
                        for calls in groups:
                            batch = list(prompts(cache, proc.tokenizer, calls))
                            assert max(len(x.ids) for x in batch) * len(calls) <= 4096
                            results = ink_writer.write(
                                net, batch, limit=calls[0]["limit"]
                            )
                            for row, answer in zip(calls, results, strict=True):
                                items.append(
                                    dict(**row, **responses.archive(z, seen, answer))
                                )
                                counts[kind].update(
                                    calls=1,
                                    decisions=len(answer.decisions),
                                    cells=len(answer.displayed.ink),
                                    **{answer.stop: 1},
                                )
                    stamp = dict(
                        start=start,
                        items=c.rows(out / "items.jsonl.gz", items),
                        glyphs=c.sha(out / "glyphs.zip"),
                        distinct=len(seen),
                        seconds=monotonic() - begin,
                        groups=len(groups),
                    )
                    c.save(out / "block.json", stamp)
                    out.rename(folder / str(start))
                    hashes.append(stamp)
                print(
                    kind,
                    start + 32,
                    counts[kind]["cells"],
                    round(monotonic() - begin, 2),
                    flush=True,
                )
    assert counts["page"]["calls"] == 320 and counts["question"]["calls"] == 640
    s.publish(
        "notes",
        t,
        paths,
        baseline=pin,
        blocks=hashes,
        counts=counts,
        gpu=gpu,
        instruction=g.COPY,
        visual=c.digest(c.orjson.dumps(jobs)),
        disk_bytes=sum(p.stat().st_size for p in folder.glob("*/*")),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
