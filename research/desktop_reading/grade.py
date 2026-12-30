"""Same scorers and official reference addresses, bound to the new CPU outputs."""

from collections import Counter
import re
import sys
from zipfile import ZipFile
import numpy as np

from research.stream_camera import grade, verify, select, origin, render, study as s
from research.stream_camera.grade import NAMES, ARMS, DEVICES, measure, targets, join
from research.stream_camera.verify import one
from research.paired_type import grade as mixed, verify as review
from . import study as desk, emit
from .study import c


# The two traversal orders below mirror stream_camera.grade.generate and
# stream_camera.verify.rederive. Only the new outputs, media and roster
# join have a different address. Labels never enter the previous stages.
def generate(pin, census, response, archive, ledger):
    receipt, responses, rendered, source = join(pin)
    pool = list(s.rows(source, select.SOURCES))
    raw = {name: origin.original(name) for name in NAMES}
    measures = {(x["index"], x["view"]): x for x in s.rows(rendered, render.GEOMETRY)}
    assert len(measures) == 2 * len(pool)
    predictions = {
        (r["position"], r["view"], r["arm"]): r for r in desk.rows(response, ledger)
    }
    assert len(predictions) == 9 * len(pool)
    with ZipFile(desk.file(response, archive)) as blobs:
        for i, row in enumerate(pool):
            collection = row["corpus"]
            p = raw[collection][row["document"]]["paragraphs"][row["paragraph"]]
            assert (
                i == row["ordinal"]
                and c.digest(select.preserve(p["context"])) == row["id"]
            )
            gold = []
            for j, q in enumerate(p["qas"][:2]):
                assert (
                    c.digest(q["id"]) == row["identifiers"][j]
                    and select.preserve(q["question"]) == row["questions"][j]
                )
                refs = targets(row["passage"], q["answers"])
                gold.append(refs)
                tab = census[collection]
                tab["alternatives"] += len(refs)
                tab["unlocated"] += sum(not ids for _, ids in refs)
                tab["without_reference"] += int(not refs)
                tab["without_location"] += int(not any(ids for _, ids in refs))
            units = {}
            for face in DEVICES:
                coordinates = measures[i, face]
                assert coordinates["id"] == row["id"]
                film = coordinates["items"][0]
                lanes = {}
                for arm in ARMS:
                    sample = predictions[i, face if arm != "clean" else "clean", arm]
                    assert sample["id"] == row["id"]
                    answers = [
                        measure(o, film, row, refs, arm, query, blobs)
                        for o, refs, query in zip(
                            sample["events"], gold, row["questions"], strict=True
                        )
                    ]
                    both = int(all(a["exact"] for a in answers))
                    lanes[arm] = dict(
                        open=sample["open_seconds"],
                        total=sample["seconds"],
                        answers=[dict(record, both=both) for record in answers],
                    )
                units[face] = lanes
            yield dict(
                id=row["id"],
                ordinal=i,
                corpus=collection,
                cluster=row["cluster"],
                modes=units,
            )


def rederive(pin, response, ledger):
    receipt, answers, media, study = grade.join(pin)
    roster = list(s.rows(study, select.SOURCES))
    originals = {name: origin.original(name) for name in ("wiki", "reddit")}
    geometry = {
        (r["id"], r["view"]): r["items"][0] for r in s.rows(media, render.GEOMETRY)
    }
    n = len(roster)
    table = np.full((n, 2, 5, 2, 5), np.nan)
    total = 0
    for attempt in desk.rows(response, ledger):
        i = attempt["position"]
        row = roster[i]
        key, face = attempt["arm"], attempt["view"]
        paper = originals[row["corpus"]][row["document"]]["paragraphs"][
            row["paragraph"]
        ]
        assert re.sub(r"\s", " ", paper["context"]) == row["passage"]
        coord = None if key in {"displaced", "clean"} else geometry[row["id"], face]
        for view in render.VIEWS if key == "clean" else [face]:
            dest = table[i, render.VIEWS.index(view), grade.ARMS.index(key)]
            assert np.isnan(dest).all()
            for j, event in enumerate(attempt["events"]):
                gold = paper["qas"][j]["answers"]
                dest[j, :4] = one(row["passage"], gold, event, coord)
            dest[:, 4] = dest[:, 1].prod()
        total += 2
    assert total == n * 18 and np.isfinite(table).all()
    return table, roster


def english(report, camera, archive, ledger):
    pin = report["seal"]
    counts = {name: Counter() for name in NAMES}
    records = list(generate(pin, counts, camera, archive, ledger))
    stats = grade.strata(records)
    gates = grade.gates(stats)
    diagnosis = grade.diagnostics(records)
    matrix, rows = rederive(pin, camera, ledger)
    assert [p["id"] for p in rows] == [p["id"] for p in records]
    assert np.array_equal(matrix, grade.pack(records)[..., :5])
    drift = verify.recount(rows, matrix, stats)
    qualifies = verify.eligible(stats)
    assert qualifies == all(gates.values())
    return records, dict(
        values=stats,
        references=counts,
        counts=diagnosis,
        gates=gates,
        qualifies=qualifies,
        statistics=matrix.size,
        interval_drift=drift,
    )


def bilingual(report, camera, archive, ledger):
    _, docs, refs = mixed.references(report["seal"])
    with ZipFile(desk.file(camera, archive)) as z:
        records = [mixed.once(v, docs, refs, z) for v in desk.rows(camera, ledger)]
    totals = mixed.summarize_all(records)
    effects = mixed.contrasts(records)
    rule = mixed.decide(effects, totals, report["parameters"], report["speed"])
    # The separate speed probe was run on the GPU. It plays no part
    # in the accuracy and parameter criteria. Do not attribute its
    # measurement to the CPU.
    result = dict(
        summary=totals,
        contrasts=effects,
        parameters=report["parameters"],
        decision=rule,
        timing_device="original GPU",
        selected_before=report["decision"]["selected"],
    )
    with ZipFile(desk.file(camera, archive)) as z:
        result["audit"] = review.recount(
            z, desk.rows(camera, ledger), records, docs, refs, result
        )
    result["recount"] = review.decision(result)
    result["qualifies"] = (
        rule["selected"] is not None and rule["selected"] == result["selected_before"]
    )
    return records, result


def main(mode, pin):
    archive, ledger = desk.keys(mode)
    stage = "result-" + mode
    src = emit.directory(mode)
    t, b = desk.begin(
        stage,
        desk.R / "grade.py",
        desk.R / "emit.py",
        c.check(desk.path("seal-" + mode), pin),
        *(
            root / (file + ".py")
            for root in (s.R, mixed.s.R)
            for file in ("grade", "verify", "study")
        ),
        *select.paths(),
        c.check(mixed.SHEET.OUT, mixed.REFERENCE),
    )
    seal = desk.read("seal-" + mode, pin)
    assert seal["verified"]
    camera = desk.read(mode, seal["source"])
    _, _, _, report = emit.previous(mode, camera["delivery"])
    b.update(
        c.pins(
            [
                src.path("result"),
                src.path("check"),
                src.path("seal"),
                src.path("delivery"),
            ]
        )
    )
    b.update(report["bindings"])
    score = english if mode == "english" else bilingual
    rows, result = score(report, camera, archive, ledger)
    output = "scores-" + mode + ".jsonl.gz"
    assert isinstance(result["qualifies"], bool)
    desk.finish(
        stage,
        t,
        b,
        seal=pin,
        files={output: c.rows(desk.W / output, rows)},
        verified=True,
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
