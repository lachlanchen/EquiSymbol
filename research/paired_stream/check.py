"""Decode the archived marks and trace a citation back to the original photo."""

import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from research.visual_desk import nhc_score as source
from research.visual_desk.nhc import checked, sha, dump
from equisymbol.paired_stream import PairedStrip, parts
from . import base as b


def scores(old, meta, answer, key):
    """An index always refers to the original photo, not its new sheet."""
    s = meta["strips"]
    text = s["answer"]["text"]
    exact = text is not None and source.clean(text) == source.clean(key["text"])
    raw = s["page"]["packet"] == old["strips"]["page"]["packet"]
    out = dict(
        exact=exact,
        original=raw,
        quote=meta["action"] == "quote",
        aligned=False,
        located=False,
        hit=False,
    )
    if not out["quote"]:
        assert not any(x["kind"] == "quote" for x in meta["locations"])
        return out
    (where,) = [x for x in meta["locations"] if x["kind"] == "quote"]
    i, j = where["start"], where["stop"]
    boxes = old["strips"]["page"]["boxes"]
    assert 0 <= i < j <= len(boxes) == s["page"]["marks"]
    assert j - i == len(answer.characters)
    actual = []
    for (x, y, r, h), c in zip(boxes[i:j], answer.characters, strict=True):
        if c is None or not c.isspace():
            actual.append(((x + r) / 2, (y + h) / 2))
    count = len(source.align(actual, key["boxes"]))
    here = bool(
        count and 5 * count >= 4 * len(actual) and 5 * count >= 4 * len(key["boxes"])
    )
    out.update(aligned=here, located=raw and here, hit=raw and exact and here)
    return out


def saved(root, item, kind):
    path = root / kind / item["id"]
    meta = json.loads(checked(path / "record.json", item["saved"]))
    assert meta["reader"] == "printed" and meta["native"] and not meta["used_previous"]
    assert all(sha(path / k) == v for k, v in meta["files"].items())
    assert item["digest"] == b.canonical(b.state(meta))
    assert (
        meta["input"]
        == meta["question_input"]
        == dict(picture="image", paired="paired", raw="glyphs", reading="glyphs")[kind]
    )
    fields = {k: source.recovered(meta, path, k)[0] for k in meta["strips"]}
    if meta["action"] == "quote":
        (loc,) = [x for x in meta["locations"] if x["kind"] == "quote"]
        i, j = loc["start"], loc["stop"]
        assert (
            fields["page"].ink.cells[i:j]
            == fields.get("original", fields["answer"]).ink.cells
        )
    return meta, fields["answer"]


def entry(kind, meta, old):
    x, y = b.state(meta), b.state(old)
    ca, cb = x["choice"], y["choice"]
    return dict(
        matches=x == y,
        reading=x["reading"] == y["reading"],
        query=x["query"] == y["query"],
        identical_answer=(ca["answer"], ca["image"], ca["framed"])
        == (cb["answer"], cb["image"], cb["framed"]),
        addresses=ca["locations"] == cb["locations"],
        action=ca["action"] == cb["action"],
        same_choice=ca == cb,
        chosen_raw=ca["quote"] == cb["quote"],
        mass=ca["mass"] == cb["mass"],
        same_crop_pair=x["page"] == y["page"] and x["capture"] == y["capture"],
        stop=ca["stop"] == cb["stop"],
        control=kind in ("raw", "reading"),
    )


def estimates(ledger):
    times = {}
    for rec in ledger["passes"]:
        k = rec["route"]
        durations = [r["seconds"] for r in rec["rows"]]
        assert len(durations) == 26 and min(durations) > 0
        times.setdefault(k, []).append(
            dict(
                seconds=sum(durations),
                median=median(durations),
                errors=sum(bool(r["failed"]) for r in rec["rows"]),
            )
        )
    speeds = [
        p["seconds"] / q["seconds"]
        for p, q in zip(times["picture"], times["paired"], strict=True)
    ]
    return times, speeds


def main(pin):
    b.cpu()
    t = perf_counter()
    base = json.loads(checked(b.OUT / "replay.json", pin))
    assert base["attempts"] == 156 and base["reports"] == 13
    verify = b.bindings()
    assert all(base[k] == v for k, v in verify.items())
    ledger = json.loads(checked(b.INDEX, base["records"]))
    release = json.loads(checked(b.PUBLIC / "reports-result.json", b.MARKS))
    assert release["applications"] == b.APPS and release["program"] == sha(
        Path(source.__file__)
    )
    old_rows = [
        x
        for x in json.loads(
            checked(b.original.ROOT / "judgments.json", release["rows"])
        )
        if x["view"] == "both"
    ]
    refs = json.loads(
        checked(b.original.ROOT / "keys.json", b.original.check_panel()["reference"])
    )
    folders = b.WORK / "reports"
    routes = ("picture", "paired", "raw", "reading")
    jobs = ledger["passes"]
    assert [(u["route"], u["run"]) for u in jobs] == [
        ("picture", 0),
        ("paired", 0),
        ("paired", 1),
        ("picture", 1),
        ("raw", 2),
        ("reading", 2),
    ]
    batches = {(u["route"], u["run"]): u["rows"] for u in jobs}
    statuses = {}
    receipts = []
    totals = dict(
        paired_pages=0,
        paired_questions=0,
        photos=0,
        questions=0,
        original_cells=0,
        changed_marks=0,
        question_cells=0,
    )
    for j, ((row, old, page, question), mark, key) in enumerate(
        zip(b.roster(), old_rows, refs, strict=True)
    ):
        ident = row["id"]
        assert ident == key["id"] == mark["id"]
        repeat = source.located(row, old, key)
        assert all(
            mark[k] == repeat[k]
            for k in (
                "answer",
                "image",
                "text",
                "exact",
                "located",
                "hit",
                "start",
                "stop",
            )
        )
        record = ledger["pages"][j // 2]
        assert (
            record["index"] == j // 2 + 1 == row["source"]
            and sha(page) == record["picture"]
        )
        folder = folders / str(record["index"])
        pair = []
        s = old["strips"]
        for ix, keys in [(0, ("page", "view")), (1 + j % 2, ("capture", "question"))]:
            file = record["files"][ix]
            packet = checked(folder / file["file"], file["sha"])
            item = PairedStrip.loads(packet)
            assert (
                item.eqr == packet
                and len(item) == file["marks"]
                and len(packet) == file["bytes"]
            )
            assert (
                [sha(p) for p in parts(packet)]
                == [file["raw"], file["reading"]]
                == [s.get(n, s[keys[0]])["packet"] for n in keys]
            )
            pair.append(packet)
        if j % 2 == 0:
            totals["paired_pages"] += len(pair[0])
            totals["photos"] += len(page)
            totals["original_cells"] += s["page"]["marks"]
            totals["changed_marks"] += len(old["changed"])
        totals["paired_questions"] += len(pair[1])
        totals["question_cells"] += s["question"]["marks"]
        totals["questions"] += len(question)
        served = {}
        for kind in routes:
            trial = batches[(kind, 2 if kind in ("raw", "reading") else 0)][j]
            need = dict(
                picture=[sha(page), sha(question)],
                paired=[sha(p) for p in pair],
                raw=[s["page"]["packet"], s["question"]["packet"]],
                reading=[s.get("view", s["page"])["packet"], s["question"]["packet"]],
            )[kind]
            assert trial["id"] == ident and need == trial["inputs"]
            result = dict(**trial)
            if trial["failed"] is None:
                meta, ans = saved(folders, trial, kind)
                result.update(
                    entry(kind, meta, old),
                    **scores(old, meta, ans, key),
                    reply=meta["strips"]["answer"]["packet"],
                    picture=meta["strips"]["answer"]["png"],
                )
                if kind in ("picture", "paired"):
                    assert result["hit"] == repeat["hit"] or not result["matches"]
                else:
                    assert (
                        b.state(meta)["page"] == need[0]
                        and b.state(meta)["query"] == need[1]
                    )
            if kind in ("picture", "paired"):
                again = batches[(kind, 1)][j]
                assert again["id"] == ident and again["inputs"] == need
                result.update(
                    second=again,
                    repeat=not trial["failed"]
                    and not again["failed"]
                    and again["digest"] == trial["digest"],
                )
            served[kind] = result
        receipts.append(
            dict(
                id=ident,
                source=record["index"],
                prior=row["packet"],
                prior_decision=b.canonical(b.state(old)),
                hit=repeat["hit"],
                runs=served,
            )
        )
    for k in routes:
        rows = [r["runs"][k] for r in receipts]
        stats = "original reading query identical_answer action addresses same_choice chosen_raw mass matches same_crop_pair stop quote exact aligned located hit"
        if k in ("picture", "paired"):
            stats += " repeat"
        statuses[k] = dict(
            **{f: sum(bool(r.get(f)) for r in rows) for f in stats.split()},
            errors=sum(r["failed"] is not None for r in rows),
            both=sum(
                bool(x.get("hit") and y.get("hit"))
                for x, y in zip(rows[::2], rows[1::2], strict=True)
            ),
        )
    assert (
        len(receipts) == 26
        and sum(r["hit"] for r in receipts) == release["table"]["both"]["hit"]
    )
    rows = dump(b.OUT / "records.json", dict(reports=ledger["pages"], items=receipts))
    timed, factors = estimates(ledger)
    same = all(
        statuses[k]["matches"] == statuses[k]["repeat"] == 26 for k in routes[:2]
    )
    b.close(
        "comparison",
        dict(
            replay=pin,
            original_marks=b.MARKS,
            records=rows,
            totals=totals,
            table=statuses,
            timing=timed,
            factors=factors,
            equal=same,
            faster=same and min(factors) > 1,
            seconds=perf_counter() - t,
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
