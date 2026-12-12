"""Grade first-branch routing, including declines, and original-to-prediction round trips."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import statistics
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from radial.stream_folio import Folio
from radial.stream_rubbing_reader import Rubbing
from research import emit_stream_rubbing_reader as emitted
from research.emit_stream_whole_drawing import donors
from research import grade_stream_consensus_drawing as old
from research.stream_rubbings import images, rows, sha, cpu, receipt, verify, write
from research.stream_exam_kit import load_rows, save_rows
from research.stream_bone_pairs import arrays, take, panel

DEST = emitted.OUT / "result.json"
SCORES = emitted.TEMP / "grades.jsonl.gz"


def open_release(pin):
    record = verify(emitted.FREEZE, pin)
    if (
        not __debug__
        or emitted.code() != record["code"]
        or record["previous"] != emitted.PREDICTION
        or record["plan"] != sha(emitted.OUT / "plan.md")
        or sha(emitted.SHEETS) != record["archive"]
        or sha(emitted.MASKS) != record["masks"]
    ):
        raise ValueError("incomplete CPU release")
    observations = list(load_rows(emitted.EVENTS, record["ledger"]))
    assert Counter(r["part"] for r in observations) == record["counts"]
    assert all(record["counts"][p] == n for p, n in emitted.old.PANELS.items())
    assert record["counts"]["additional"] == 540 and record["counts"]["clay"] == 30
    assert record["counts"]["charts"] > 0 and record["counts"]["columns"] == 96
    with np.load(emitted.MASKS) as z:
        masks = z["brush"]
        threshold = z["base"]
    assert len(masks) == len(threshold) == sum(record["signs"].values())
    at = 0
    with ZipFile(emitted.SHEETS) as z:
        members = defaultdict(list)
        for name in z.namelist():
            kind, group, filename = name.split("/")
            members[kind, int(group)].append(name)
        for i, item in enumerate(observations):
            assert i == item["index"]
            if not item["accepted"]:
                assert ("prediction", i) not in members and ("original", i) not in members
                continue
            n = len(item["rects"])
            assert item["at"] == at and n >= 3 and item["material"]
            for kind in ("original", "prediction"):
                pages = members.pop((kind, i))
                f = Folio.join(z.read(v) for v in pages)
                assert len(pages) == item[kind]["frames"] and len(f) == n
                assert f.fingerprint == item[kind]["fingerprint"]
                if kind == "prediction":
                    pix = np.stack([g.pixels()[:, :, 0] == 0 for g in f.cells])
                    assert np.array_equal(pix, masks[at : at + n])
            at += n
        assert not members and at == len(masks)
    return record, observations, masks, threshold


def route_stats(obs):
    cost = [r["seconds"] for r in obs if r["accepted"]]
    delta = [abs(r["original_score"] - r["score"]) for r in obs if r["original_score"] is not None]
    return dict(
        inputs=len(obs),
        gate=sum(r["material"] for r in obs),
        accepted=len(cost),
        unique_inputs=len({r["key"] for r in obs}),
        roles={
            k: dict(n=len(g), positive=sum(r["accepted"] for r in g))
            for k in sorted({r["kind"] for r in obs})
            if (g := [x for x in obs if x["kind"] == k])
        },
        prior_scores=len(delta),
        different=sum(v != 0 for v in delta),
        maximum_score_drift=max(delta, default=None),
        median_seconds=statistics.median(cost) if cost else None,
        median_draw=statistics.median(r["draw_seconds"] for r in obs if r["accepted"]) if cost else None,
        median_probe=statistics.median(r["screen_seconds"] for r in obs),
    )


def grade(part, items, info, proposals, painter, arts, previous, masks, control):
    """Evaluate identical denominators and control assignment for the CPU path.

    For forming the donor list alone, a declined page is inspected on request.
    Such a page still returns zero marks to its own primary automatic trial.
    """
    from research.grade_stream_rubbing_camera import micro

    source = verify(old.CROP, previous["freeze"])
    members = panel(source["source"], part)
    truth = {p.index: m for p, m in zip(members, take(arts, members, "facsimile") == 0, strict=True)}
    refs = rows(info, part, "reference")
    public = verify(old.FREEZE, verify(old.RESULT, emitted.PREDICTION)["freeze"])
    _, original = old.paths(part)
    assert sha(original) == public["panels"][part]["arrays"]
    with np.load(original, allow_pickle=False) as v:
        prior = v["brush"]
        counts = v["counts"]
    pinned = np.cumsum(np.r_[0, counts])
    stats = Counter()
    views = []
    storage = []
    for j, ((r, image), item, release) in enumerate(
        zip(images(info, part), items, proposals, strict=True)
    ):
        assert r["raw"] == item["key"] and r == release["sample"] and j == item["ordinal"]
        if item["accepted"]:
            first = item["at"]
            n = len(item["rects"])
            body = masks[first : first + n]
            modern = [q["box"] for q in item["rects"]]
            old_boxes = [q["box"] for q in release["camera"]["rects"]]
            stats["different_boxes"] += modern != old_boxes
            assert len(old_boxes) == counts[j]
            if modern == old_boxes:
                assert item["original"]["fingerprint"] == release["camera"]["original"]
                before = prior[pinned[j] : pinned[j + 1]]
                stats["aligned"] += n
                stats["different_drawings"] += int(np.any(before != body, axis=(1, 2)).sum())
                stats["different_pixels"] += int((before != body).sum())
            else:
                stats["unaligned"] += n
        else:
            check = painter.inspect(image, requested=True)
            assert not check.admitted
            n = len(check.signs)
            if n:
                drawing = painter.draw(check)
                body = np.stack([c.pixels()[:, :, 0] == 0 for c in drawing.output.cells])
                stats["exchange_only"] += n
            else:
                body = None
        views.append(n)
        if n:
            storage.append(body)
    brush = np.concatenate(storage)
    swap = donors(views)
    start = np.cumsum([0] + views)
    sides = []
    detail = []
    with np.load(old.ROOT.parent / (part + "-image.npz"), allow_pickle=False) as a:
        supplied = old.dice(a["brush"], take(arts, members, "facsimile") == 0)
    place = {p.index: i for i, p in enumerate(members)}
    for j, (item, t) in enumerate(zip(items, refs, strict=True)):
        sites = t["sites"]
        n = views[j] if item["accepted"] else 0
        links = old.hits(t, {"rects": item.get("rects", [])})["edges"]
        scores = np.zeros(4)
        if links:
            g, p, _ = zip(*links, strict=True)
            pixel = np.stack([truth[sites[v]["address"]] for v in g])
            target_ix = np.array([place[sites[v]["address"]] for v in g])
            at = np.array(p)
            ways = (brush[start[j] + at], control[item["at"] + at], brush[swap[start[j] + at]])
            scores = np.stack([old.dice(v, pixel) for v in ways] + [supplied[target_ix]]).sum(1)
        data = [len(sites), n, len(links), int(item["accepted"]), *scores.tolist()]
        sides.append(data)
        detail.append(dict(part=part, ordinal=j, measures=data, links=links))
    mat = np.asarray(sides, dtype="f8")
    return dict(
        localization=micro(mat[:, :3].astype("i8")), drawing=old.comparison(mat, True), drift=stats
    ), detail


def run(pin):
    import torch

    start = perf_counter()
    cg = cpu()
    if DEST.exists() or SCORES.exists():
        raise FileExistsError(DEST)
    record, events, brush, base = open_release(pin)
    parts = defaultdict(list)
    for row in events:
        parts[row["part"]].append(row)
    counts = {k: route_stats(v) for k, v in parts.items()}
    good = [p for p in ("heji", "huadong")]
    extras = ("charts", "columns")
    unexpected = sum(c["accepted"] for k, c in counts.items() if k not in good)
    clear = not any(
        x["accepted"]
        and (x["part"] in (*extras, "clay", "additional") or x["kind"] in ("strips", "tablet", "new"))
        for x in events
    )
    old_frame = verify(old.RESULT, emitted.PREDICTION)
    previous = verify(old.OUT.parents[2] / "result.json", old_frame["reference"])
    info, pred = old.restore(old.OPTICS)
    arrays0 = arrays(("facsimile",))["facsimile"]
    painter = Rubbing.load()
    report = {}
    raw = []
    for part in good:
        results, detail = grade(
            part, parts[part], info, pred[part], painter, arrays0, previous, brush, base
        )
        report[part] = results
        raw.extend(detail)
        print(part, results, flush=True)
    success = bool(
        clear
        and unexpected <= 2
        and all(
            report[part]["localization"]["f1"] >= level
            and report[part]["drawing"]["accepted"]
            and report[part]["drawing"]["soft_f1"]["brush"] > 0.25
            for part, level in zip(good, (0.8, 0.65), strict=True)
        )
    )
    inventory = ["media/strips/gate.json", "camera.json", "camera.safetensors", "../brush.safetensors"]
    sizes = {
        str((emitted.ROOT / p).resolve().relative_to(Path.cwd())): (emitted.ROOT / p).stat().st_size
        for p in inventory
    }
    write(
        DEST,
        dict(
            freeze=pin,
            code=sha(__file__),
            inputs=record["counts"],
            replay=report,
            routing=counts,
            unexpected=unexpected,
            protected=clear,
            automatic=success,
            assets=sizes,
            asset_bytes=sum(sizes.values()),
            torch=str(torch.__version__),
            ledger=save_rows(SCORES, raw),
            cost=receipt(cg, start),
        ),
    )
    print(sha(DEST), unexpected, clear, success)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    run(p.parse_args().pin)
