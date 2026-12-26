from io import BytesIO
from zipfile import ZipFile
from types import SimpleNamespace
import pytest

from research.ink_spacing import project, grade, recount, study


def test_three_independent_checks():
    samples = [("abc def", "abcd"), ("ghi", "g"), ("", ""), ("一二 三", "一 四")]
    for a, b in samples:
        assert recount.similarity(a, b) == pytest.approx(grade.metric.chrf(a, b))


def test_utility_reversed_at_floor():
    cases = []
    repeated = []
    for i in range(178):
        arms = {}
        for key in study.VIEWS:
            small = key in ("typeset", "close", "exchange")
            arms[key] = dict(
                score=0.0 if key == "exchange" else i % 2,
                stop="stop",
                exact=0,
                clean=1,
                blank=0,
                malformed=0,
                feedback=2,
                positions=64 if small else 81,
                prompt=156,
            )
        cases.append(dict(answers=arms, genre="test"))
        repeated.append(
            {
                k: (u["score"], u["positions"], u["prompt"], u["feedback"])
                for k, u in arms.items()
            }
        )
    report = grade.estimate(cases)
    assert report["compositor"] and not report["plus_desk"]
    assert max(recount.confirm("en-zh", repeated, report)) < 1e-12


def test_prompt_processor_and_independent_edges(tmp_path):
    # Use the local processor if installed, without the language model.
    if not project.fetch.SOURCE.is_dir():
        pytest.skip("Local visual processor unavailable")
    bank = project.prepare.Store(project.processor(), BytesIO())
    cases = [
        dict(
            id=str(i),
            family=str(i),
            task="wmt22",
            genre="illustrative",
            question=project.c.TRANSLATE[lang[-2:]],
            page=sentence,
            subset=lang,
        )
        for i, (lang, sentence) in enumerate(
            (
                ("en-zh", "This page keeps the same pixels."),
                ("en-zh", "a real example. " * 10),
                ("zh-en", "你好世界。"),
                ("zh-en", "甲乙丙子午\n这里。" * 10),
            )
        )
    ]
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "x") as z:
        turns = project.construct(cases, bank, z)
    cache = SimpleNamespace(turns=turns, sheets=archive)
    n, slots = recount.geometry(cache)
    assert n > 0 and slots["exchange"] == slots["close"]
    assert [r["donor"] for r in turns] == [1, 0, 3, 2]
