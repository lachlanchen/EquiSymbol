"""Check the new screening, masked comparison and bootstrap before touching the files."""

from hashlib import sha1
import pytest

from research.retained_answers import survey as s, film_score as results
from research.paired_refusal import stories, recount


def test_fixed_bytes():
    data = b"abc"
    oid = sha1(b"blob 3\0abc").hexdigest()
    assert s.bound(data, 3, oid) == data
    for value in (b"no", b"abd", data + b" "):
        with pytest.raises(ValueError):
            s.bound(value, 3, oid)


def test_absent_fields_and_overlap():
    prior = [
        dict(
            id="used",
            title="ABC",
            plot="x" * 50,
            qa=[dict(question="First?", no_answer=True, answers=[])],
        )
    ]
    assert s.labels_exist([prior])
    assert not s.labels_exist([[dict(qa=[dict(question="First?")])]])
    pool = [
        dict(movie=m, titles=(t,), plots=(p, "u"))
        for m, t, p in [
            ("used", "diff", "q"),
            ("2", "abc", "n"),
            ("3", "j", "x" * 50),
            ("4", "b", "!" + "X" * 47),
            ("ok", "y", "x" * 46),
        ]
    ]
    trace = {}
    seen, answers = s.remove_seen(pool, [prior], trace)
    assert seen == {"used", "2", "3", "4"} and answers == {s.c.identity("First?")}
    assert trace["development"]["fragment"] == 2
    assert trace["development"]["title"] == 1


def test_answerability_crossing_and_small_groups():
    hit = dict(
        response=dict(stop="complete", output=dict(text="The forest")),
        gate=dict(declined=False),
    )
    silent = dict(response=None, gate=dict(declined=True))
    q = dict(first=dict(answers=["forest"]), second=dict(answers=[]))
    old = dict(parts=dict(page=hit, paired=hit, unconstrained=silent))
    new = dict(parts=dict(page=hit, paired=silent, unconstrained=silent))
    sample = {
        k: stories.pair((old, new), q, k) for k in ("page", "paired", "unconstrained")
    }
    assert [v["both"] for v in sample.values()] == [0, 1, 0]
    assert results.choose(old, "unconstrained")["parts"]["paired"] == silent
    assert stories.pair((old, dict(error="image")), q, "paired")["both"] == 0
    for n in (9, 24):
        data = [
            dict(mode=mode, id=i, movie=i, supported="first", **sample)
            for i in range(n)
            for mode in ("typed", "pictured")
        ]
        for arm in results.METHODS:
            rows = results.reduce(data, arm)
            stats = stories.report(rows, 3, 100)
            calculations, err = recount.verify(rows, stats, 3, 100)
            assert (calculations == 0) == (n < 24)
            assert err == 0
            est = stats["pictured_all"]["estimates"]
            if n >= 24:
                assert est["both"]["change"] == [float(arm == "paired")] * 3
            else:
                assert est is None
