"""Production output path with two artificial QA examples. No benchmark access."""

from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pytest
import torch

from radial.stream_glance_reader import Reader, Selector
from radial.stream_unlabelled_reader import Input
from research import grade_stream_link as grade
from research import emit_stream_link as run
from research.stream_legend import write, sha
from research.stream_exam_kit import load_rows


def test_quotient_properties():
    rng = np.random.default_rng(23)
    for i in range(1, 29):
        for j in (1, 5, 12, 19, 301):
            ids = rng.integers(0, 8, size=i + j)
            assert np.array_equal(run.metric.runs(ids, i), grade.independent(ids, i)[1])


def panel(tmp_path, monkeypatch):
    engine = grade.Shaper()
    press = run.data.Press()
    all_views = []
    labels = []
    answers = []
    for i, (lang, question, phrase, term) in enumerate(
        [
            ("en", "Which colours?", "Green and grey.", "Green"),
            ("zh", "天空是什么颜色？", "绿色小树，蓝色的天。", "蓝色"),
        ]
    ):
        q, p = engine(question), engine(phrase)
        a = run.data.labels(q)
        b = run.data.labels(p)
        meta = dict(question=a, source=b, offsets=p.offsets, displayed={}, variants=[])
        for k in run.data.views(lang):
            if k == "same":
                v = p.cells
                printed = b
            else:
                v, edits, printed = press.replace(
                    p.cells,
                    b,
                    {"蓝": "藍", "绿": "綠"} if k == "forms" else {},
                    Counter(),
                    defaultdict(set),
                )
                if edits:
                    assert k == "forms"
                    meta["variants"] = edits
            case = dict(
                id=i,
                index=i,
                group=str(i),
                view=k,
                language=lang,
                question=q.fingerprint,
                passage=v.fingerprint,
            )
            all_views.append((case, q.cells, v, p.cells))
            meta["displayed"][k] = printed
        labels.append(meta)
        begin = phrase.index(term)
        spans = run.data.roster.boundaries(p, dict(offset=[begin, begin + len(term)], answers=[term]))
        answers.append(
            dict(
                index=i,
                panel="reserve",
                group=str(i),
                text=phrase,
                p_pixels=p.fingerprint,
                q_pixels=q.fingerprint,
                offsets=p.offsets,
                answers=spans,
            )
        )

    def use(module, key, content):
        path = tmp_path / (key + ".json")
        write(path, content)
        monkeypatch.setattr(module, key, path)
        return sha(path)

    ink = use(run.data, "CLUSTERS", labels)
    use(run.data, "SCHEDULE", dict(clusters=ink, n=len(all_views)))
    golden = use(run.data.roster, "RESPONSE", answers)
    pin = use(run.data.roster, "REPORT", dict(references=golden))
    monkeypatch.setattr(run.data, "RESERVED", pin)
    monkeypatch.setattr(run.data, "inputs", lambda pin: iter(all_views))
    return all_views


def test_physical_trial_full(tmp_path, monkeypatch):
    torch.manual_seed(92)
    folder = tmp_path / "archive"
    folder.mkdir()
    monkeypatch.setattr(run, "NEW", folder)
    panel(tmp_path, monkeypatch)
    small = Reader(Selector("shift").eval().requires_grad_(False), compiled=False)

    class TestCamera:
        def observe(self, pairs):
            row = small.observe(pairs)
            return Input(row.page, torch.nn.functional.pad(row.bank, (128, 0)))

        def choose(self, pairs, state, record):
            keep = Input(state.page, state.bank[:, 128:])
            return small.choose(pairs, keep, record=lambda _, v: record(state, v))

    matcher = run.metric.Link(
        {k: v.detach().numpy() for k, v in run.training.Metric().state_dict().items()}
    )
    monkeypatch.setattr(run.metric.Link, "load", lambda p: matcher)
    seal = run.capture(folder, small, TestCamera(), matcher)
    seal["bindings"] = dict(matcher="fixture")
    f = "answers.jsonl.gz"
    samples = list(load_rows(folder / f, seal["files"][f]))
    assert grade.verify(samples, seal)["all_answers"] == 35
    rows = list(grade.assess(samples))
    report = grade.analyze(rows)
    assert report["groups"]["zh_forms"]["all_changed_form"] == 1
    assert report["groups"]["en_same"]["marks"]["exact"]["identical_runs"] == 1
    assert not report["decision"]["primary"]
    assert all(v["answers"]["exact"] == v["answers"]["whole"] for v in rows)
    # The archive audit rejects changed physical locations *before* grade access.
    samples[-1]["arms"]["exact"]["left"] += 1
    with pytest.raises((AssertionError, ValueError, ArithmeticError, RuntimeError)):
        grade.verify(samples, seal)


def test_binding_paths():
    assert all(Path(p).is_file() for p in (*run.BOUND, *grade.BOUND))
