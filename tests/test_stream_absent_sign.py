"""Check the extra outcome, exact tied cuts, and grouping before exposure."""

from dataclasses import replace
import numpy as np
import pytest

from radial.stream_open_sign import Match, Dictionary, SCALE
from radial.stream_absent_sign import probabilities, Keep
from research.grade_stream_absent_sign import (
    groups,
    arrays,
    choose,
    fit_offset,
    scores,
    assess,
    contrast,
    flags,
)


def test_common_shift():
    rel = Match(0, 0.9999, 0.23, -0.25, True)
    high = replace(rel, cosine=0.8, next_cosine=0.32)
    small = probabilities(rel, 8, 0.45)
    big = probabilities(high, 8, 0.45)
    assert small.conditional == big.conditional and small.absent > 0.999 and big.known_top > 0.99
    double = probabilities(replace(rel, probability=rel.probability / 2), 16, 0.45)
    assert double.absent == small.absent and double.known_top * 2 == small.known_top
    assert Keep(0.45, 0.5).decide(rel, 8)[0] == "preserved"
    assert Keep(0.45, 0.5).decide(high, 8)[0] == "matched"
    assert Keep(0.45, 0.1).decide(replace(high, next_cosine=high.cosine), 8)[0] == "ambiguous"
    assert Keep(0.45, None).decide(high, 8)[0] == "no_cutoff"
    with pytest.raises(ValueError):
        Keep(float("nan"), 0.7)


def test_direct_softmax():
    rng = np.random.default_rng(983)
    for k in (2, 17, 32):
        model = Dictionary.enroll([rng.normal(size=(1, 128)) for _ in range(k)])
        for _ in range(5):
            q = rng.normal(size=128).astype(np.float32)
            v = model.read(q, 0.91)
            b = 0.12
            law = probabilities(v, k, b)
            atoms = np.exp(
                SCALE
                * (model.centers @ (q / np.linalg.norm(q, axis=-1, keepdims=True))).astype(np.float64)
            )
            mass = k * np.exp(SCALE * b)
            assert law.absent == pytest.approx(mass / (atoms.sum() + mass), abs=2e-14)
            assert law.known_top == pytest.approx(atoms.max() / (atoms.sum() + mass), abs=2e-14)


def test_choice_and_threshold():
    observed = []
    for query in range(50):
        for state in ("own", "next"):
            supported = state == "own"
            observed.append(
                dict(
                    rank=1 if supported else None,
                    row=query,
                    target=query,
                    best=query if supported else -1,
                    group=query // 2,
                    count=32,
                    role=state,
                    similarity=0.75 if supported else 0.26,
                    second=0.2 if supported else -0.29,
                    relative=0.96,
                )
            )
    a = arrays(observed)
    b = fit_offset(a)
    assert 0.3 < b < 0.55
    v = scores(a, b)
    assert choose(a, v["relative"]) is None
    assert choose(a, v["absolute"]) == 0.75
    assert choose(a, v["keep"]) == max(v["keep"])
    results, values, actions = assess(observed, b, {k: choose(a, q) for k, q in v.items()})
    effects = contrast(values, actions)
    assert effects["relative"]["correct"]["limits"] == [1, 1]
    assert flags(results, effects) == {"relative": True, "fixed": True, "absolute": False}
    assert results["methods"]["keep"]["precision_low_prevalence"] == 1


def test_different_banks():
    mask = np.arange(371) % 3 == 2
    dt = {"novel": mask}
    one, two = groups(dt, "dev"), groups(dt, "test")
    assert sorted(np.concatenate(one + two)) == list(np.flatnonzero(mask))
    assert all(16 <= len(group) <= 32 for group in one + two)
