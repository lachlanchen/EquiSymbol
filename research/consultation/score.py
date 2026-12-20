"""After all four conditions are sealed, trace each heading and answer to its actual marks."""

from collections import Counter
from types import SimpleNamespace
from zipfile import ZipFile
import sys

import numpy as np

from equisymbol.visual_dialogue import library, columns
from . import read as m, choose as s
from .read import c, volume, ink, responses, r

RESULT = s.E / "result.json"
LOG = s.W / "grades.jsonl.gz"


class Marks:
    """An archived heading has the same packet law in a combined file store."""

    def __init__(self, z):
        self.z = z

    def read(self, name):
        return self.z.read(name.removesuffix(".eqg"))


def equal(a, b):
    return c.orjson.dumps(a, option=c.orjson.OPT_SORT_KEYS) == c.orjson.dumps(
        b, option=c.orjson.OPT_SORT_KEYS
    )


def replay(book, row, q, op, z):
    evidence = op["evidence"]
    question = m.restore(z, op["question"])
    if op["view"] == "typed":
        assert question == r.take(q["text"])
    else:
        assert (
            question.page and question.picture().tobytes() == s.photograph(q).tobytes()
        )
    assert ink.visual_hash(question.picture()) == evidence["question"]
    name = evidence["heading"]
    files = evidence["files"]
    addressed = {k: m.fetch(z, d) for k, d in files.items()}
    if name["stop"] == "address":
        crop = r.opaque(addressed["heading.eqg"])
        assert name["valid"] and len(crop) == 1 and crop.fingerprint == name["visible"]
        assert crop.cells[0].digest == evidence["point"]["crop"]
        assert evidence["point"]["match"]["title"] == name["text"]
        assert files["heading-marks.eqg"] == files["heading.eqg"]
        assert evidence["point"]["verification"]["route"] == "point"
        title = SimpleNamespace(text=name["text"], complete=True)
    else:
        title = responses.replay(
            Marks(z),
            dict(
                marks=files["heading-marks.eqg"],
                packet=files["heading.eqg"],
                record=name,
                limit=columns.MAX_TITLE,
            ),
            set(),
        )
    table, status = library.read_page(book, title)
    assert status == evidence["status"]
    if table is None:
        assert "sheet" not in evidence
        return False
    picture, boxes = table.render()
    assert (
        m.restore(z, {key: files["entry/" + key] for key in r.PAGE}).picture().tobytes()
        == picture.tobytes()
    )
    assert (
        ink.visual_hash(picture) == evidence["sheet"]
        and table.title == evidence["title"]
    )
    assert equal(
        evidence["rows"],
        [dict(box=x, **y.record()) for x, y in zip(boxes, table.rows, strict=True)],
    )
    cells = r.opaque(addressed["rows.eqg"])
    assert cells.cells == tuple(t.ink for t in table.rows)
    return table.title == row["title"] and evidence["sheet"] == row["sheet"]


def hit(answer, expected, allowed):
    return bool(
        allowed
        and answer is not None
        and answer.complete
        and c.normalize(answer.text) == c.normalize(expected)
    )


def grade(panel, all_rows, heading, source, outputs, assets, answers):
    refs = list(
        c.consume(s.DATA / "references.jsonl.gz", source["files"]["references"])
    )
    assert len(refs) == len(panel)
    lookup = {x["rank"]: x for x in panel}
    truth = {x["rank"]: x["answers"] for x in refs}
    seen = set()
    results = []
    with volume.library() as book:
        for x, g in zip(panel, refs, strict=True):
            assert x["rank"] == g["rank"]
            fields = {s.field: s for s in m.named_table(book, x).rows}
            for k in g["answers"]:
                slot = fields[k["field"]]
                assert (
                    slot.reading == k["text"]
                    and slot.ink.digest == k["ink"]
                    and equal(slot.addresses[0], k["address"])
                )
        for (x, q, key), op, rec in zip(
            m.requests(panel), heading, outputs, strict=True
        ):
            assert all(op[n] == rec[n] == key[n] for n in key)
            opened = replay(book, x, q, op, assets)
            expected = truth[x["rank"]][key["index"]]["text"]
            pages = {
                "alone": None,
                "opened": op["evidence"].get("sheet"),
                "supplied": x["sheet"],
                "exchanged": lookup[x["donor"]]["sheet"],
            }
            scores = {}
            assert set(rec["turns"]) == set(m.MODES)
            for name, turn in rec["turns"].items():
                if turn is None:
                    assert name == "opened" and op["evidence"]["status"] != "opened"
                    answer = None
                else:
                    assert turn["source"] == pages[name] and (
                        name == "alone" or pages[name]
                    )
                    if turn["reuse"]:
                        assert name == "supplied" and turn == dict(
                            rec["turns"]["opened"], reuse=True
                        )
                    answer = responses.replay(answers, turn["answer"], seen)
                allow = name != "opened" or opened
                done = answer is not None and answer.complete
                scores[name] = dict(
                    correct=hit(answer, expected, allow),
                    spelling=hit(answer, expected, True),
                    literal=bool(allow and done and answer.text == expected),
                    complete=done,
                    cap=answer is not None and answer.stop == "cap",
                    missing=answer is None,
                    decisions=len(answer.feedback) if answer else 0,
                    seconds=turn["elapsed"] if turn else None,
                )
            results.append(
                dict(
                    **key,
                    pool=x["pool"],
                    family=x["family"],
                    kind=x["kind"],
                    asked=q["language"],
                    right_page=opened,
                    status=op["evidence"]["status"],
                    seconds=op["evidence"]["lookup_s"],
                    scores=scores,
                )
            )
    assert {x + ".eqg" for x in seen} == set(answers.namelist())
    assert all_rows["requests"] == len(results)
    return results


def difference(x, y, ix):
    d = x.astype(float) - y.astype(float)
    return dict(
        mean=float(d.mean()),
        interval=np.quantile(d[ix].mean(axis=1), [0.025, 0.975]).tolist(),
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
    )


def describe(rows, rng):
    size = len(rows) // 2
    assert size >= 1
    assert len(rows) == 2 * size and len({r["family"] for r in rows}) == size
    for i in range(size):
        a, b = rows[2 * i : 2 * i + 2]
        assert (
            a["rank"] == b["rank"]
            and a["index"] == 0
            and b["index"] == 1
            and a["asked"] != b["asked"]
        )
    ix = rng.integers(size, size=(10000, size))
    stats = {}
    both = {}
    for name in m.MODES:
        lane = [r["scores"][name] for r in rows]
        both[name] = (
            np.array([t["correct"] for t in lane], bool).reshape(-1, 2).all(axis=1)
        )
        metrics = {
            k: sum(t[k] for t in lane)
            for k in [
                "correct",
                "spelling",
                "literal",
                "complete",
                "cap",
                "missing",
                "decisions",
            ]
        }
        stats[name] = dict(
            **metrics,
            both=int(both[name].sum()),
            writing_s=sum(t["seconds"] or 0.0 for t in lane),
            by_language={
                lang: sum(
                    r["scores"][name]["correct"] for r in rows if r["asked"] == lang
                )
                for lang in ("zh", "en")
            },
        )
    paired = {
        p + "-" + q: difference(both[p], both[q], ix)
        for p, q in (
            ("opened", "alone"),
            ("opened", "exchanged"),
            ("supplied", "opened"),
        )
    }
    address = sum(x["right_page"] for x in rows)
    checks = dict(
        half=bool(stats["opened"]["correct"] >= size),
        improves=paired["opened-alone"]["interval"][0] > 0,
        uses_source=paired["opened-exchanged"]["interval"][0] > 0,
    )
    return dict(
        entries=size,
        questions=len(rows),
        right_entry=address,
        wrong_entry=sum(t["status"] == "opened" for t in rows) - address,
        status=Counter(r["status"] for r in rows),
        lookup_s=sum(t["seconds"] for t in rows),
        counts=stats,
        pairs=paired,
        checks=checks,
        passed=all(checks.values()),
    )


def run(pin):
    start = c.start()
    final = m.closed(m.FINAL, pin)
    op = m.closed(m.OPEN, final["bindings"][str(m.OPEN)])
    assert op["source"] == final["source"] and final["model"] == op["model"]
    source = c.read(s.SOURCE, op["source"])
    panel = s.source(op["source"])

    def logs(info, path):
        return c.consume(
            s.W / path.stem / "log.jsonl.gz", info["files"]["log.jsonl.gz"]
        )

    with ZipFile(s.W / "openings/assets.zip") as z, ZipFile(
        s.W / "free/answers.zip"
    ) as y:
        data = grade(panel, final, logs(op, m.OPEN), source, logs(final, m.FINAL), z, y)
    rng = np.random.Generator(np.random.PCG64(s.STUDY))
    groups = {
        g + "-" + k: describe(
            [r for r in data if r["pool"] == g and r["view"] == k], rng
        )
        for g in s.GROUPS
        for k in m.V
    }
    passed = all(g["passed"] for g in groups.values())
    report = dict(
        freeze=pin,
        bindings=c.pins([s.R / "score.py"]),
        groups=groups,
        passed=passed,
        ledger=c.rows(LOG, data),
        cost=c.cost(start),
    )
    print("decision", passed, c.save(RESULT, report), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
