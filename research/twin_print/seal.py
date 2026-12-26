"""Authenticate every layout, history, stroke and stop before any target join."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
from research.visual_dialogue import common as c, responses
from research.ink_prediction import emit
from research.printed_language import seal as early
from research.recent_reading import seal as latest
from . import study as s, write

LEDGER = s.W / "sealed" / "readings.jsonl.gz"


def verified(pins):
    assert set(pins) == set(s.ARMS)
    arms = {k: s.read("write-" + k, pins[k]) for k in s.ARMS}
    for k, v in arms.items():
        assert v["arm"] == k and set(v["results"]) == set(write.PANELS)
        for p in write.PANELS:
            assert v["results"][p]["stamp"] == write.stamp(k + "/" + p, v["bindings"])
    for field in ("fit", "data", "pilot", "news"):
        assert len({v[field] for v in arms.values()}) == 1
    a = arms["plane"]
    return arms, write.sources(a["data"], a["pilot"], a["news"])


def readable(text, output):
    value = output.displayed
    return bool(
        text
        and text.strip()
        and "\ufffd" not in text
        and not value.unidentified
        and not value.corrections
        and text == "".join(value.characters)
        and len(text) == len(value.ink)
    )


def walk(cache, arm, report):
    for start, part in zip(
        range(0, len(cache.seq), write.PART), report["parts"], strict=True
    ):
        batch = cache.seq[start : start + write.PART]
        emit.validate(part, batch, start, report["stamp"])
        folder = write.directory(arm, start)
        if c.read(folder / "part.json") != part:
            raise ValueError("Changed part")
        rows = c.consume(folder / emit.ITEMS, part["files"][emit.ITEMS])
        seen = set()
        with ZipFile(
            c.check(folder / emit.PACKETS, part["files"][emit.PACKETS])
        ) as archive:
            for i, ((call,), row) in enumerate(zip(batch, rows, strict=True), start):
                assert i == call.i
                addr = emit.address(cache.turns[i], call, i)
                assert all(row[k] == v for k, v in addr.items())
                output = responses.replay(archive, row, seen)
                assert row["record"]["valid"] == output.complete
                if output.text is not None:
                    assert output.text == "".join(output.displayed.characters)
                yield row, output
            assert len(seen) == part["assets"] == len(archive.namelist())
            assert set(archive.namelist()) == {x + ".eqg" for x in seen}


def restore(arms, sources, prior):
    for panel, cache in write.sheets(*sources):
        with cache:
            for arm, report in arms.items():
                chunks = report["results"][panel]
                for turn, (row, out) in zip(
                    cache.turns, walk(cache, arm + "/" + panel, chunks), strict=True
                ):
                    rec = row["record"]
                    i = turn["row"]
                    assert row["id"] == turn["id"] and 1 <= len(rec["feedback"]) <= 128
                    if panel == "reserved":
                        assert row["images"] == [turn["source"]]
                    ans = dict(
                        arm=arm,
                        panel=panel,
                        case=row["id"],
                        row=i,
                        source=turn["source"],
                        view=turn["view"],
                        images=row["images"],
                        packet=row["packet"],
                        raw=row["marks"],
                        steps=len(rec["feedback"]),
                        visible=rec["visible"],
                        size=rec["size"],
                        stop=out.stop,
                        clear=readable(out.text, out),
                        answer=out.text,
                        seconds=chunks["parts"][i // write.PART]["batch_s"][
                            i % write.PART
                        ],
                    )
                    if panel == "reserved":
                        ans.update(
                            article=turn["ordinal"],
                            layout=turn["layout"],
                            question=turn["i"],
                        )
                    elif panel == "news":
                        ans.update(article=turn["article"], question=turn["question"])
                    if panel != "reserved" and arm == "plane":
                        history = prior[panel][ans["case"]]
                        for k in [
                            "source",
                            "packet",
                            "visible",
                            "raw",
                            "steps",
                            "size",
                            "clear",
                            "stop",
                            "answer",
                        ]:
                            if history[k] != ans[k]:
                                raise ValueError(f"Prior {panel} failed {k} at {i}")
                    yield ans
                print(panel, arm, len(cache.seq), flush=True)


def controls(refs):
    result = {}
    for name, module in (("pilot", early), ("news", latest)):
        hist = module.s.read("sealed", refs[name])
        data = c.consume(module.REVIEW / module.LEDGER, hist["private"])
        result[name] = {
            x["case"]: x
            for x in data
            if x["arm"] == "plane" and (name == "news" or "__qa_" in x["case"])
        }
    assert len(result["pilot"]) == 192 and len(result["news"]) == 384
    return result


def validate(receipt, restore_again=False):
    arms, sources = verified(receipt["arms"])
    rows = list(c.consume(LEDGER, receipt["private"]))
    assert len(rows) == receipt["responses"] == 3 * (sources[0]["test"] + 576)
    if restore_again:
        assert rows == list(restore(arms, sources, controls(receipt["controls"])))
    return rows


def main(plane, mean, affinity, pilot, news):
    t = s.begin("sealed")
    pins = dict(plane=plane, mean=mean, affinity=affinity)
    refs = dict(pilot=pilot, news=news)
    arms, sources = verified(pins)
    prior = controls(refs)
    b = s.bind(
        s.R / "seal.py",
        early.s.R / "seal.py",
        latest.s.R / "seal.py",
        early.s.path("sealed"),
        latest.s.path("sealed"),
        *(s.path("write-" + k) for k in s.ARMS),
    )
    for a in arms.values():
        b |= a["bindings"]
    if LEDGER.parent.exists():
        raise FileExistsError(LEDGER.parent)
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp) / "sealed"
        folder.mkdir()
        rows = list(restore(arms, sources, prior))
        assert (
            len(rows)
            == len({(r["arm"], r["panel"], r["row"]) for r in rows})
            == 3 * (sources[0]["test"] + 576)
        )
        sha = c.rows(folder / LEDGER.name, rows)
        c.verify(b)
        folder.rename(LEDGER.parent)
    a = arms["plane"]
    s.publish(
        "sealed",
        t,
        b,
        arms=pins,
        controls=refs,
        fit=a["fit"],
        data=a["data"],
        pilot=a["pilot"],
        news=a["news"],
        private=sha,
        responses=len(rows),
        prior_exact=576,
        labels_read=False,
        groups=Counter(r["panel"] for r in rows),
        stops=Counter(r["stop"] for r in rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
