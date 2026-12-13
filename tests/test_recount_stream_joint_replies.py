"""Check repeated-family units, direction reversal and incomplete rows."""

import sqlite3
import pytest
import numpy as np
from research.recount_stream_joint_replies import KEYS, matched, recalc
from research.grade_stream_joint_replies import summaries, FIELDS
from radial.stream_dialogue_binding import LAYOUTS


def test_matched_recount():
    rng = np.random.default_rng(7641)
    db = sqlite3.connect(":memory:")
    db.execute(
        "create table votes(arm text,lang integer,grp integer,"
        + ",".join(k + " integer" for k in KEYS)
        + ")"
    )
    stats = []
    for arm in ("native", "small"):
        for i in range(512):
            flags = {v: {f: bool(rng.integers(2)) for f in FIELDS} for v in LAYOUTS}
            views = all(k["full_statement"] for k in flags.values())
            stats.append(
                dict(
                    index=i // 4,
                    arm=arm,
                    language=i // 2 % 2,
                    reverse=i % 2,
                    rows=flags,
                    all_views=views,
                    field="analysis",
                )
            )
            v = {**flags["intact"], "all_views": views}
            db.execute(
                "insert into votes values(" + ",".join(["?"] * (len(KEYS) + 3)) + ")",
                [arm, i // 2 % 2, i // 4, *[int(v[k]) for k in KEYS]],
            )
    score, diff = summaries(stats)
    table = dict(scores=score, compact_minus_native=diff)
    assert matched(db, table)[0] == 14
    db.execute("delete from votes where rowid=1")
    with pytest.raises(AssertionError):
        matched(db, table)
    db.close()


def test_orders():
    ref = dict(images=["a", "b"], order=[0, 1], record="test", head="二", pronunciation="èr")
    out = dict(raw="二 èr origin [2]", valid=True, images=["b", "a"], stop="eos")
    source = dict(key="二", record="test")
    fact = [("analysis", 2, "origin")]
    values = recalc(
        "native",
        dict(reverse=True),
        "intact",
        ref,
        fact,
        source,
        out,
        {"strict": True, "formation": True},
    )
    assert values["full_statement"]
    with pytest.raises(AssertionError):
        recalc("native", dict(reverse=False), "intact", ref, fact, source, out, {"strict": True})
    recalc("native", dict(reverse=False), "substitute", ref, fact, source, out, {"strict": True})
