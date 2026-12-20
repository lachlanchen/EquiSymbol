"""Check whole-document weighting and the separation between the three claims."""

import numpy as np
import pytest
from research.paired_meaning import capture as c, translation as t


def quality(x, ended=True, wrong=0.07):
    return dict(
        answer=dict(valid=ended, stop="eos" if ended else "limit"),
        grades=dict(ended=int(ended), ended_chrf=x * ended, ended_wrong=wrong * ended),
    )


def panel(task, lengths=("aaabbcd", "aabbd")):
    rows = []
    for (lang, to), docs in zip(t.news.ORDER, lengths, strict=True):
        for i, doc in enumerate(docs):
            uid = lang + str(i)
            out = {
                k: quality(x)
                for k, x in zip(t.ARMS, [0.8, 0.3, 0.35, 0.5, 0.63], strict=True)
            }
            out.update({k + "_inverse": quality(0.2) for k in c.NEW})
            if task != t.TASK:
                out["folded"] = quality(0.1)
                out["tied_inverse"] = quality(0.2)
            rows.append(
                dict(
                    corpus=task,
                    id=uid,
                    key=uid,
                    source=lang,
                    direction=to,
                    doc=doc,
                    answer=uid,
                    outputs=out,
                )
            )
    return rows


def test_gate():
    def test(p, ok=True):
        return t.assess(t.TASK, t.estimates(t.TASK, p, 71), ok)

    rows = panel(t.TASK)
    a = test(rows)
    assert a["content"] and a["signed_order"]
    assert not a["arms"]["order"]["shared"]["retention"]
    assert a["arms"]["order"]["tied"]["gain"]
    assert not test(rows, False)["signed_order"]
    for row in rows:
        row["outputs"]["order"] = quality(0.97 if row["direction"] == "zh" else 0.49)
    a = test(rows)
    assert a["content"] and not a["signed_order"]
    assert a["arms"]["order"]["practice"]["gain"]
    for row in rows:
        row["outputs"]["order"] = quality(0.98, wrong=0.98)
    assert not test(rows)["signed_order"]
    for row in rows:
        row["outputs"]["order"] = quality(0.96)
    rows[0]["outputs"]["order"] = quality(0.99, False)
    assert not test(rows)["signed_order"]
    with pytest.raises(ValueError):
        test(rows + rows[:1])


def test_independent_unbalanced_article_recount():
    rows = panel(t.TASK)
    repeats = 215
    for r in rows:
        r["outputs"]["order"] = quality(float(r["doc"] == "a"))
    got = t.estimates(t.TASK, rows, repeats)["macro"]["ranges"]["order"]
    generator = np.random.default_rng(603521)
    samples = np.zeros(repeats)
    for docs in ("aaabbcd", "aabbd"):
        units = list(dict.fromkeys(docs))
        for i, select in enumerate(
            generator.integers(len(units), size=(repeats, len(units)))
        ):
            segment = [a for x in select for a in docs if a == units[x]]
            samples[i] += 0.5 * segment.count("a") / len(segment)
    assert got["mean"] == pytest.approx((3 / 7 + 2 / 5) / 2)
    np.testing.assert_allclose(
        [got["lo"], got["hi"]], np.quantile(samples, [0.025, 0.975])
    )
    controls = t.past.donors(rows)
    assert all(controls[r["id"]]["doc"] != r["doc"] for r in rows)


def test_recurrence():
    rows = panel("wmt20")
    expected = t.past.estimates("wmt20", rows, trials=51)
    observed = t.estimates("wmt20", rows, 51)
    t.earlier_unchanged("wmt20", observed, expected)
    expected["groups"]["wmt20_en"]["arms"]["shared"]["scores"]["ended"] -= 1
    with pytest.raises(AssertionError):
        t.earlier_unchanged("wmt20", observed, expected)


def test_pair_retained_in_both_directions():
    out = []
    for i in range(20):
        for d in ("en", "zh"):
            methods = {a: quality(0.5) for a in t.names("fresh")}
            methods["order"] = quality(float((i % 2 == 0) == (d == "en")))
            methods.update({k + "_inverse": quality(0.1) for k in t.NEW})
            out.append(
                dict(corpus="opus", key=i, direction=d, id=d + str(i), outputs=methods)
            )
    exact = t.estimates("fresh", out, 82)
    change = exact["macro"]["difference"]["order/mean"]
    assert change["lo"] == change["hi"] == 0.0
    assert "shared" not in exact["macro"]["ranges"]
    out[-1], out[1] = out[1], out[-1]
    with pytest.raises(ValueError):
        t.estimates("fresh", out, 12)


def test_common_closure(tmp_path, monkeypatch):
    assert all(c.tasks(k) == (c.TASK,) for k in c.OLD)
    assert all(c.tasks(k) == (c.TASK, *c.original.tasks("tied")) for k in c.NEW)
    monkeypatch.setattr(c, "PUBLIC", tmp_path)
    monkeypatch.setattr(
        c.original, "raw", lambda task, a, name: tmp_path / task / a / name
    )
    monkeypatch.setattr(c.original, "limits", lambda val: None)
    with pytest.raises(ValueError):
        c.authenticated({}, dict.fromkeys(c.ARMS[:-1], "bad"))
    b = dict(
        versions={a: a for a in c.ARMS},
        models={a: "v" + a for a in c.ARMS},
        old=dict(camera="abc"),
    )
    pins = {}
    for a in c.ARMS:
        tasks = {}
        for task, k in c.keys(a):
            f = c.original.raw(task, a, k)
            c.write(f, dict(name=k))
            tasks.setdefault(task, dict(outputs={}))["outputs"][k] = dict(
                n=1, file=c.sha(f)
            )
        inv = dict(
            writer_weights=b["models"][a],
            locked=True,
            total=c.original.interface.TOTAL,
            camera_file="abc",
        )
        c.write(
            c.destination(a),
            dict(
                arm=a,
                binding=b,
                model="v" + a,
                release=a,
                tasks=tasks,
                inventory=inv,
                cost={},
            ),
        )
        pins[a] = c.sha(c.destination(a))
    assert tuple(c.authenticated(b, pins)) == c.ARMS
    c.write(c.original.raw("printed", "mean", "printed"), {})
    with pytest.raises(AssertionError):
        c.authenticated(b, pins)
