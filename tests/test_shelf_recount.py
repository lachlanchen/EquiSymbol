from research.reading_shelf import grade, order, recount
from research.reading_library.book_result import canonical
import numpy as np


def test_unequal_editions_permutation_and_limits():
    rng = np.random.default_rng(776)
    n = 21
    vectors = {
        k: rng.integers(-2, 3, (size, 5))
        for k, size in (("pages", 12), ("picture", n), ("typed", n))
    }
    raw = rng.normal(size=(n, 12))
    features, _ = order.permutations(raw, vectors)
    for i in range(n):
        x, y = [vectors["pages"] @ vectors[k][i] for k in ("picture", "typed")]
        perms, ties = recount.components(raw[i], x, y)
        np.testing.assert_array_equal(perms, features["web"][i])
        np.testing.assert_array_equal(ties, features["web_ties"][i])
    grades = grade.grade(
        features,
        "web",
        (np.arange(n) % 12).tolist(),
        ["b"] * 5 + ["a"] * 3 + ["x"] * 13,
    )
    estimate = grade.estimate(grades)
    estimate["editions"] = dict(sorted(estimate["editions"].items()))
    assert recount.check_set(grades, estimate, grade.v.MODES) == (6, 0)


def test_answer_comparison_boundaries():
    for text in (
        "12:30.",
        "Te-st",
        "１,０万",
        "a:不",
        "35.7!",
        "1/2 -12",
        "",
        "! .:;",
        ".9 .",
        "9.3–4",
        "+ⅰ",
    ):
        assert canonical(text) == recount.clean(text)
