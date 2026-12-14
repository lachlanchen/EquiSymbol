"""Time native readings on the first 12 doubly questioned mixed pages per language."""

from collections import defaultdict
from time import perf_counter
from statistics import median
from pathlib import Path
import sys

from radial.stream_quote_page import Page
from radial.stream_quote_evidence import FIT, read as choose
from radial.stream_passage_pointer import Reader
from radial.stream_folio import Folio
from research import grade_stream_stopped_choice as grade
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt
from research.replay_stream_unlabelled_reader import draw


def main(guard):
    group = cpu()
    t = perf_counter()
    check = grade.OUT.parent / "verification.json"
    destination = grade.OUT.parent / "processor.json"
    if (
        destination.exists()
        or not __debug__
        or sha(check) != guard
        or guard != "c2875142f61eda1424a07b530ace92c56698b64dd3ed9e148a854819260b12e7"
    ):
        raise ValueError("Require terminal audit without prior replay")
    result = read(grade.OUT)
    assert (
        sha(grade.OUT) == "4b8062463cbb141cb6ad33d5f3dfd89d6d277523fc11c5a0a0c5395e0e8317b9"
        and result["decision"]["native"]["eligible"]
    )
    pins = [
        "81f0da6eb78bffcae7d2ab0b92917df483cd6bcdbfd8a0fad63b1dbeb328c9a5",
        "a0ea596f2d46ba8245a16a12c05b62bfae6d1c499dd16016f7c6d2c2365f3f67",
    ]
    rows, raw, release = grade.run.verify(pins)
    marks = list(load_rows(grade.LEDGER, result["ledger"]))
    cases = defaultdict(list)
    for idx, r in enumerate(marks):
        assert r["index"] == idx
        if r["view"] == "mixed" and r["task"] == "new" and len(cases[r["lang"]]) < 24:
            cases[r["lang"]].append(idx)
    assert set(cases) == {"en", "zh"} and all(
        len({marks[i]["doc"] for i in batch}) == 12 for batch in cases.values()
    )
    start = perf_counter()
    engine = Reader.load("native", FIT)
    restore = perf_counter() - start
    ledger = []
    groups = {}
    for lang in ("en", "zh"):
        stats = []
        for i in cases[lang]:
            record = release["native"][i]
            q, p = grade.run.base.cases.case(engine.joint, rows[i])
            # Use the identical unlabelled cell representation as the image reader.
            start = perf_counter()
            answer, evidence = choose(engine, Page.prepare(q), Page.prepare(p))
            wall = perf_counter() - start
            address = record["winners"]["stopped"]["address"]
            same = evidence["selected_address"] == address
            if same:
                assert answer.marks.visual.fingerprint == record["arms"]["native-stopped"]["sha256"]
            j = answer.positions[len(answer.positions) // 2]
            mark = draw(i)
            updated = Folio(p.cells[:j] + (mark,) + p.cells[j + 1 :])
            assert updated.fingerprint != p.fingerprint and mark.text is None
            response, info = choose(engine, Page.prepare(q), Page.prepare(updated))
            kept = j in response.positions
            if kept:
                assert response.marks.visual.cells[response.positions.index(j)].digest == mark.digest
            assert (
                response.marks.visual.strip_labels() == updated.take(response.positions).strip_labels()
            )
            item = dict(
                index=i,
                lang=lang,
                original=p.fingerprint,
                query=q.fingerprint,
                wall=wall,
                answer=answer.marks.visual.fingerprint,
                address=address,
                observed=evidence["selected_address"],
                same=same,
                kept=kept,
                changed=evidence["changed"],
                selected=answer.positions,
                typed_reading_same=tuple(raw[i]["words"])
                == (answer.question_guess, answer.document_guess),
                strokes=mark.digest,
                edited=j,
                second=response.positions,
                total=evidence["legal"],
                examined=evidence["considered"],
                interval=evidence["probability_bounds"],
                same_edges=answer.positions == response.positions,
                after=info["selected_address"],
                base=evidence["base_seconds"],
                extra=evidence["additional_seconds"],
            )
            stats.append(item)
            ledger.append(item)
            if len(stats) % 6 == 0:
                print(lang, len(stats), round(perf_counter() - t, 2), flush=True)
        groups[lang] = dict(
            rows=len(stats),
            matches=sum(r["same"] for r in stats),
            unchanged_readings=sum(r["typed_reading_same"] for r in stats),
            recovered=sum(r["kept"] for r in stats),
            unchanged_edges=sum(r["same_edges"] for r in stats),
            first_seconds=stats[0]["wall"],
            median_warm=median(r["wall"] for r in stats[1:]),
            median_extra=median(r["extra"] for r in stats[1:]),
        )
    cost = receipt(group, t)
    response = dict(
        audit=guard,
        fit=FIT,
        data=pins,
        source=sha(grade.LEDGER),
        load=restore,
        bindings={
            p: sha(p)
            for p in [
                "radial/stream_quote_evidence.py",
                "radial/stream_passage_pointer.py",
                "radial/stream_interval_likelihood.py",
                "radial/stream_quote_page.py",
                "research/replay_stream_unlabelled_reader.py",
                str(Path(__file__).relative_to(Path.cwd())),
            ]
        },
        records=ledger,
        summary=groups,
        eligible=all(s["recovered"] for s in groups.values()),
        cost=cost,
    )
    write(destination, response)
    print(sha(destination), response["summary"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
