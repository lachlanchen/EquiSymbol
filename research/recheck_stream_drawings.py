"""Recount every soft-F1 numerator from the two sets of archived image frames."""

import argparse
from collections import defaultdict
import math
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from radial.stream_folio import Folio
from radial.stream_tracing import patch
from research import emit_stream_whole_drawing as first
from research import emit_stream_consensus_drawing as second
from research import grade_stream_consensus_drawing as current
from research import grade_stream_whole_drawing as previous
from research.stream_bone_pairs import arrays, panel, take
from research.stream_rubbings import sha, cpu, receipt, rows, images, verify, write
from research.stream_exam_kit import load_rows


def intersections(truth, rects):
    graph = {}
    for i, member in enumerate(truth["sites"]):
        left, t, r, b = member["box"]
        for j, v in enumerate(rects):
            a, c, x, y = v["box"]
            num = max(0, min(r, x) - max(left, a)) * max(0, min(b, y) - max(t, c))
            denom = (r - left) * (b - t) + (x - a) * (y - c) - num
            if 2 * num >= denom:
                graph[i, j] = num / denom
    if not graph:
        return []
    source = sorted({a for a, b in graph})
    dest = sorted({b for a, b in graph})
    cost = np.array(
        [
            [-(1 + min(len(source), len(dest)) + graph[i, j]) if (i, j) in graph else 0 for j in dest]
            for i in source
        ]
    )
    a, b = linear_sum_assignment(cost)
    return [(source[i], dest[j]) for i, j in zip(a, b, strict=True) if cost[i, j] < 0]


def fraction(a, b):
    # Count a union and exclusive differences using integers, without the training metric.
    u = int((a | b).sum())
    d = int((a ^ b).sum())
    return 2 * (u - d) / (2 * u - d)


def gallery(crop, pred, target, source):
    strip = Image.new("RGB", (4 * 128, 128), "white")
    if crop is None:
        items = [source, None, None, target]
    else:
        items = [source, crop, pred, target]
    for i, item in enumerate(items):
        if item is None:
            continue
        piece = item.convert("RGB")
        s = 128 / max(piece.size)
        piece = piece.resize(tuple(max(1, round(p * s)) for p in piece.size), Image.Resampling.NEAREST)
        strip.paste(piece, (i * 128 + (128 - piece.width) // 2, (128 - piece.height) // 2))
    return strip


def replay(part, info, predictions, truth, freeze, report, ledger, method, gates):
    recent = gates is not None
    path, table = (second.paths if recent else first.files)(part)
    note = freeze["panels" if recent else "results"][part]
    assert sha(path) == note["original_and_prediction" if recent else "original_and_predictions"]
    assert sha(table) == note["arrays"]
    refs = rows(info, part, "reference")
    assert len(refs) == len(predictions) == len(ledger)
    samples = {}
    for_print = {}
    measures = []
    maxerr = 0.0
    with np.load(table, allow_pickle=False) as stored, ZipFile(path) as z:
        counts = stored["counts"]
        start = np.cumsum(np.r_[0, counts])
        ink = stored["brush"]
        base = stored["base"]
        other = stored["donor"]
        assert len(ink) == len(base) == len(other) == start[-1]
        index = defaultdict(list)
        for name in z.namelist():
            stream, ord_, _file = name.split("/")
            index[stream, int(ord_)].append(name)
        for j, ((row, image), ans, gold, num, bound) in enumerate(
            zip(images(info, part), predictions, refs, counts, ledger, strict=True)
        ):
            assert ans["sample"] == row and row["piece"] == gold["piece"] and bound["ordinal"] == j
            rects = ans["camera"]["rects"]
            assert len(rects) == num
            is_active = num >= 3 and sum(r["score"] >= 0.22 for r in rects) >= 2
            assert bool(is_active) == ans["admitted"]
            if recent:
                assert gates[j]["key"] == row["raw"]
                is_active = is_active and gates[j]["decision"]
            edges = intersections(gold, rects)
            assert [a[:2] for a in bound["linked"]] == [list(pair) for pair in edges]
            if num:

                def reopen(kind):
                    return Folio.join(z.read(name) for name in index[kind, j]).cells

                source = reopen("original")
                predictions0 = reopen("prediction")
                assert len(predictions0) == len(source) == num
                next_page = (j + 1) % len(counts)
                while not counts[next_page]:
                    next_page = (next_page + 1) % len(counts)
                for offset, (place, orig, drawing) in enumerate(
                    zip(rects, source, predictions0, strict=True)
                ):
                    ix = start[j] + offset
                    assert image.crop(place["box"]).convert("RGBA").tobytes() == orig.rgba
                    m = drawing.pixels()
                    assert np.all(m[:, :, 3] == 255) and np.array_equal(
                        m[:, :, :3], np.repeat((255 * (~ink[ix]))[:, :, None], 3, axis=2)
                    )
                    assert int(other[ix]) == start[next_page] + offset % counts[next_page]
                patches = np.stack([patch(cell) for cell in source])
                control = first.threshold(
                    first.select_field(patches, method["plane"]), method["q"], method["flip"]
                )
                assert np.array_equal(control, base[start[j] : start[j + 1]])
            ref_by_id = {a: b for a, b in edges}
            sums = [[], [], []]
            for g, site in enumerate(gold["sites"]):
                goal = truth[site["address"]]
                r = ref_by_id.get(g)
                if r is not None:
                    ix = start[j] + r
                    for k, m in enumerate((ink[ix], base[ix], ink[other[ix]])):
                        sums[k].append(fraction(m, goal))
                state = "matched" if r is not None else "missed"
                if state not in samples:
                    samples[state] = dict(piece_index=j, site=g, returned=r)
                    for_print[state] = gallery(
                        source[r].original() if r is not None else None,
                        predictions0[r].original() if r is not None else None,
                        Image.fromarray(np.where(goal, 0, 255).astype("u1")),
                        image.crop(site["box"]),
                    )
            e = [len(gold["sites"]), num, len(edges), int(is_active), *[math.fsum(v) for v in sums]]
            maxerr = max(maxerr, float(np.abs(np.array(e) - bound["whole"][:7]).max()))
            measures.append(e)
        assert maxerr < 1e-10
    verify_image = Image.new("RGB", (512, 256), "white")
    for i, y in enumerate(["matched", "missed"]):
        verify_image.paste(for_print[y], (0, i * 128))
    local = path.parent / (part + "-audit.png")
    verify_image.save(local)
    score = report["results"][part]
    for title in ("all", "automatic" if recent else "admitted"):
        data = np.asarray(measures)
        if title != "all":
            data[data[:, 3] == 0, 1:] = 0
        s = data.sum(0)
        expected = score[title]
        assert list(s[:3]) == [expected[k] for k in ("sites", "proposed", "matched")]
        for k, v in zip(["brush", "threshold", "exchange"], 2 * s[4:] / (s[0] + s[1]), strict=True):
            assert abs(v - expected["soft_f1"][k]) < 1e-12
    return dict(
        pieces=len(measures),
        cells=len(ink),
        frames=len([k for v in index.values() for k in v]),
        maximum_sum_error=maxerr,
        selected=samples,
        sheet=sha(local),
    )


def run(pin):
    cg = cpu()
    t = perf_counter()
    digest = verify(current.RESULT, pin)
    assert (
        __debug__
        and digest["code"] == sha(current.__file__)
        and digest["measurement"] == sha(previous.__file__)
    )
    earlier = verify(previous.RESULT, digest["previous"])
    paired = verify(
        previous.CROP, verify(second.OUT.parents[2] / "result.json", digest["reference"])["freeze"]
    )
    shapes = arrays(("facsimile",))["facsimile"]
    _, method = first.admitted(second.TRACER)
    gates, _, _ = current.routing(verify(current.GATE, current.GUARD)["freeze"])
    results = {}
    for name, report, release, read_scores, get_stream, mask in (
        ("original", earlier, first.FREEZE, previous.SCORES, first.released, None),
        ("consensus", digest, second.FREEZE, current.SCORES, second.restore, gates),
    ):
        freeze = verify(release, report["freeze"])
        info, answers = get_stream(freeze["camera"])
        ratings = list(load_rows(read_scores, report["ledger"]))
        results[name] = {}
        for part in first.PANELS:
            members = panel(paired["source"], part)
            truth = {
                pos.index: m
                for pos, m in zip(members, take(shapes, members, "facsimile") == 0, strict=True)
            }
            ledger = [row for row in ratings if row["part"] == part]
            value = replay(
                part,
                info,
                answers[part],
                truth,
                freeze,
                report,
                ledger,
                method,
                None if mask is None else mask[part],
            )
            results[name][part] = value
            print(name, part, value, flush=True)
    out = second.OUT / "audit.json"
    write(
        out,
        dict(
            result=pin,
            parent=digest["previous"],
            checker=sha(__file__),
            results=results,
            cost=receipt(cg, t),
        ),
    )
    print(sha(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    run(p.parse_args().pin)
