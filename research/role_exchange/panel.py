"""Use the original 128 pages under changes to which answer is illustrated."""

from pathlib import Path
import json
from collections import Counter
from time import perf_counter
import os
from zipfile import ZipFile
from research.visual_roles import mixed as before, course, grade
from research.visual_boundaries import sources as v
from research.inline_reading import sources as s
from research.question_change import paths as d
from research.glyph_law.inputs import bounds
from research.stream_legend import sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import receipt

CODE = Path("research/role_exchange/")
PUBLIC = Path("evidence/stream-v1/role-exchange/")
HOME = Path(".local/stream-v1/role-exchange/")
RULE = "967ce985e91c1bbdcf90e758eae86ece794892336f071c2ffd1853c9e5fecefa"
RESULT = "c07e854b890bcf753f038f5b715a9d1d21b64a798a7c68e53a63a24538d4f73b"
OUT = PUBLIC / "panel.json"
INPUTS = HOME / "cases.jsonl.gz"
LABELS = HOME / "placement.jsonl.gz"
PHOTOS = HOME / "pages.zip"
MODES = before.MODES


def bind():
    d.check(PUBLIC / "protocol.md", RULE)
    result = d.read(grade.OUT, RESULT)
    assert result["decision"]["choice"] is None
    d.check(before.OUT, course.MIXED)
    return dict(
        protocol=RULE, earlier=RESULT, original=course.MIXED, design=before.bind(), code=sha(__file__)
    )


def selection():
    counts, roster, feed = v.renew(before.STOCK)
    selected = list(v.inputs(before.PRIOR))
    assert len(roster) == len(selected) == 128
    assert len({doc["id"] for doc, _, _ in roster}) == len(roster)
    assert {doc["id"] for doc, _, _ in roster}.isdisjoint(
        x["id"] for x in load_rows(before.INPUTS, before.verify(course.MIXED)["files"]["examples"])
    )
    for original, (doc, spans, _) in zip(selected, roster, strict=True):
        assert doc["id"] == original["id"] and doc["questions"] == original["questions"]
    return roster, feed, counts


def placed(roster, feed):
    reseen = list(load_rows(v.Y, d.read(v.OUT, before.PRIOR)["placements"]))
    for (pose, doc, tiles, gold), old in zip(v.placed(roster, feed), reseen, strict=True):
        for k in ("i", "id", "book", "spans", "side", "gap", "tiles"):
            assert json.loads(json.dumps(pose[k])) == old[k]
        yield pose, doc, tiles, gold


def build():
    start = perf_counter()
    root = bounds(8, False)
    locked = bind()
    roster, feed, counts = selection()
    if any(f.exists() for f in (OUT, INPUTS, LABELS, PHOTOS)):
        raise FileExistsError("Preserve existing cases")
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    fonts = s.fonts()
    rows, poses = [], []
    unique = set()
    stamps = set()
    tight = set()
    use = Counter()
    partial = PHOTOS.with_suffix(".part")
    with ZipFile(partial, "x") as images:
        for pose, doc, tiles, _ in placed(roster, feed):
            lang = doc["key"][:2]
            sheet = dict(i=pose["i"], id=doc["id"], key=doc["key"], questions=doc["questions"], views={})
            stamps.update(pose["tiles"])
            tight.update(map(s.crop_key, tiles))
            use[f'{lang}/{pose["side"]}/{pose["gap"]}'] += 1
            for face in s.rr.VIEWS:
                views, truth = {}, {}
                for kind, photo, _, note in before.layouts(doc, pose, fonts[lang, face], tiles):
                    raw = s.png(photo)
                    code = s.h(raw)
                    if code not in unique:
                        unique.add(code)
                        images.writestr(code, raw)
                    views[kind] = code
                    truth[kind] = note
                assert tuple(views) == MODES and len(set(views.values())) == len(MODES)
                sheet["views"][face] = views
                pose["views"][face] = truth
            rows.append(sheet)
            poses.append(pose)
    assert len(rows) == len(roster)
    sizes = Counter(x["key"][:2] for x in rows)
    summary = dict(
        total=len(rows),
        eligible=counts,
        by_book=Counter(r["key"] for r in rows),
        by_language=sizes,
        photos=len(unique),
        layouts=len(rows) * 2 * len(MODES),
        questions=4 * len(rows) * len(MODES),
        distinct_tiles=len(stamps),
        distinct_tight=len(tight),
        design=use,
        earlier_mixed_articles=0,
        earlier_both_drawings_articles=len(rows),
        reused_illustration_pool=True,
        qualified=sizes == {"en": 64, "zh": 64},
    )
    partial.replace(PHOTOS)
    files = dict(
        examples=save_rows(INPUTS, rows), placements=save_rows(LABELS, poses), photos=sha(PHOTOS)
    )
    assert (
        list(load_rows(INPUTS, files["examples"])) == rows
        and list(load_rows(LABELS, files["placements"])) == poses
    )
    with ZipFile(PHOTOS) as fd:
        assert set(fd.namelist()) == unique and all(s.h(fd.read(k)) == k for k in unique)
    assert bind() == locked
    write(OUT, dict(bindings=locked, files=files, stats=summary, cost=receipt(root, start)))
    print("role exchange", summary, sha(OUT), flush=True)


def verify(pin):
    info = d.read(OUT, pin)
    assert info["bindings"] == bind() and info["stats"]["qualified"]
    for name, path in (("examples", INPUTS), ("photos", PHOTOS), ("placements", LABELS)):
        d.check(path, info["files"][name])
    return info


def inputs(pin):
    info = verify(pin)
    for i, item in enumerate(load_rows(INPUTS, info["files"]["examples"])):
        assert item["i"] == i
        for face in s.rr.VIEWS:
            for mode in MODES:
                yield i, face, mode, item["views"][face][mode], item["questions"]
    assert i + 1 == info["stats"]["total"]


if __name__ == "__main__":
    os.umask(0o077)
    build()
