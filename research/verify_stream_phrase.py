"""From archived projections to paired title and two-image judgments. No model."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
import sys

import numpy as np

from research.check_stream_spot import (
    Joint,
    Alphabet,
    Spellings,
    Tiles,
    StreamCodec,
    reader,
    OLD,
    private,
    validate,
    representative,
    check,
)
from research.emit_stream_spot import ROWS
from research.emit_stream_phrase import PUB, HOME, FREEZE, location, load_rows, ARMS, read, sha, write
from research.stream_phrase_panel import PANEL, CARDS, KEY
from research.replay_stream_illustrated import readout
from research.emit_stream_inline import cpu, receipt

OUT = PUB / "recount.json"
REPORT = PUB / "result.json"
SPECIMENS = HOME / "first.json"
ORDER = HOME / "grades.jsonl.gz"


def replay_table(data, rows):
    n_ci = 0
    matrix = {(r["route"], r["i"]): r for r in rows}
    assert len(matrix) == len(rows)
    for key, groups in data.items():
        if key == "browser":
            for b in groups:
                assert b["scores"] == matrix[key, b["ordinal"]]["scores"]
            continue
        components = [key]
        if key.endswith("both"):
            components = [key[:-4] + v for v in ("first", "last")]
        for group, metrics in groups.items():
            take = []
            for (route, i), r in matrix.items():
                if components[0] != route:
                    continue
                accept = (
                    group == "all"
                    or group == r["language"]
                    or group == "script-" + (r["script"] or "")
                    or group == r["previous"]
                    or (group in ["forward", "reverse"] and r["reverse"] == (group == "reverse"))
                )
                if accept:
                    take.append(i)
            n = len(take)
            idx = np.random.default_rng(20270105).integers(0, n, (10000, n))
            for col, v in metrics.items():
                vals = {
                    k: np.array(
                        [int(all(matrix[sub, i]["scores"][k][col] for sub in components)) for i in take]
                    )
                    for k in ARMS
                }
                assert n == v["n"] and v["hits"] == {k: v0.sum() for k, v0 in vals.items()}
                for control, delta in v["versus"].items():
                    d = vals["varied"] - vals[control]
                    assert (
                        d.sum() / n == delta["delta"]
                        and (d > 0).sum() == delta["gain"]
                        and (d < 0).sum() == delta["loss"]
                    )
                    res = np.percentile(d[idx].sum(-1) / n, [2.5, 97.5])
                    assert np.allclose(res, delta["interval"], atol=1.0e-13, rtol=0.0)
                    n_ci += 1
    return n_ci


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert __debug__ and not OUT.exists() and sha(REPORT) == pin
    report = read(REPORT)
    seal = read(FREEZE)
    assert sha(FREEZE) == report["freeze"] and sha(PANEL) == seal["settings"]["panel"]
    enrolled = read(PANEL)
    assert enrolled["key"] == sha(KEY) and enrolled["private"] == sha(CARDS)
    answers = read(KEY)
    former = private("reserve", "key")
    assert sha(former) == validate(OLD)["samples"]["reserve"]["key"]
    previous = read(former)
    old = read(ROWS)
    rows = list(load_rows(ORDER, report["rows"]))
    joint = Joint(
        Alphabet.native(Spellings(Tiles.load()), StreamCodec.load("models/glyph-stream/bytes.json"))
    )
    inspected = []
    count = Counter()
    direct_errors = Counter()
    with reader() as shelf:
        for index, (m, file, c) in enumerate(zip(rows, seal["files"], read(CARDS), strict=True)):
            f, stamp = location(index)
            assert sha(stamp) == file
            (o,) = load_rows(f, read(stamp)["rows"])
            tag = o["tag"]
            i, route = tag["ordinal"], tag["route"]
            assert (m["route"], m["i"], m["group"], m["language"]) == (
                route,
                i,
                tag["group"],
                tag["language"],
            ) and tag == c["tag"]
            q = representative(joint, o["streams"][0])
            assert q.project() == c["body"].get("sentence", c["body"].get("question"))
            view = route.removeprefix("prior-")
            truth = None
            if route.startswith("prior-"):
                truth = previous[i]
                expected = old[i][{"last": "donor", "english": "english"}.get(view, "head")]
                assert q.project() == old[i]["questions"][view]
                if m["reverse"]:
                    truth = dict(truth, items=truth["items"][::-1], targets=truth["targets"][::-1])
            elif route == "search":
                r = answers["real"][i]
                assert r["query"] == q.project()
                expected = r["word"]
                assert r["query"][r["start"] : r["start"] + len(expected)] == expected
            elif route == "browser":
                expected = "山水"[i]
            else:
                r = answers["control"][i]
                expected = r[{"last": "other", "english": "english"}.get(view, "word")]
                order = report["figure_order"][i]
                truth = r["key"]
                assert [d["stage"] for d in truth["items"]] == order["requested"]
                assert enrolled["illustrated"][i]["target_sha"] == order["original"] == truth["targets"]
                assert order["reversed"] == bool(i & 2)
                aligned = list(reversed(truth["targets"])) if i & 2 else truth["targets"]
                assert aligned == order["aligned"]
                truth = dict(truth, targets=aligned)
            answer = {}
            shown = shelf.lookup(expected)
            for k, z in o["results"].items():
                observed = representative(joint, z["title"])
                if k == "spell":
                    s = z["call"]["raw"]
                    assert not s or s == observed.project()
                else:
                    w = z["call"]["selected"]
                    subject = w["field"] == "subject"
                    p = representative(joint, o["streams"][1]) if subject else q
                    assert observed.fingerprint == p.take(range(w["begin"], w["end"])).fingerprint
                    symbols = [joint.known(g) for g in observed.cells]
                    if all(c0 is not None for c0 in symbols):
                        s = "".join(symbols)
                    else:
                        assert subject and w["begin"] == 0 and w["end"] == len(p)
                        h = o["source"]["reading"] or ""
                        s = h if h and "\ufffc" not in h else None
                log = m["scores"][k]
                assert log["title"] == (s == expected) and s == z["literal"]
                count["titles"] += 1
                doc = shelf.lookup(s) if s else None
                assert z["found"] == (doc.head if doc else None)
                assert log["entry"] == bool(doc and shown and doc.head == shown.head)
                count["pages"] += 1
                answer[k] = dict(title=s, entry=z["found"])
                if view in ("direct", "drawing", "browser"):
                    a = o["results"][z.get("reuse", k)]["reply"]
                    blob = dict(trace=dict(a, head=s, key=z["found"]), visual=a["visual"])
                    _, _, text, ended, pictures = readout(joint, blob)
                    answer[k].update(text=text, ended=ended, pictures=pictures, visual=a["visual"])
                    count["answers"] += 1
                    if truth:
                        result = check(blob, None, truth, joint, shelf, k)
                        for field, v in result.items():
                            if field in log:
                                assert v == log[field]
                        count["illustrated"] += 1
                    else:
                        assert ended == log["ended"]
                if route == "english" and not log["title"]:
                    direct_errors[
                        k
                        + (
                            "/contains"
                            if s and expected in s
                            else "/within"
                            if s and s in expected
                            else "/different"
                        )
                    ] += 1
            if i < 4 or (route == "search" and i < 17 and i >= 13):
                inspected.append(
                    dict(
                        i=i,
                        index=index,
                        route=route,
                        q=q.project(),
                        expected=expected,
                        streams=o["streams"],
                        observed=answer,
                    )
                )
    n_ci = replay_table(report["results"], rows)
    assert count == {"titles": 4269, "pages": 4269, "answers": 1542, "illustrated": 1536}
    write(SPECIMENS, inspected)
    write(
        OUT,
        dict(
            program=sha(__file__),
            result=pin,
            verified=count,
            intervals=n_ci,
            first=len(inspected),
            english_errors=direct_errors,
            observations=sha(SPECIMENS),
            resources=receipt(cg, t),
        ),
    )
    print("verified", sha(OUT), count, n_ci, direct_errors, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
