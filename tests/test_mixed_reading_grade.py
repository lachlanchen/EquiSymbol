import numpy as np
import pytest
from research.mixed_reading import grade as g, seal as z


def test_stopped_labels():
    def rate(text, ok):
        return g.grade(
            {"status": "emitted", "record": {"text": text, "valid": ok}}, "D", 4
        )

    assert rate(" D \n", True)["exact"]
    assert not rate(" D.", True)["exact"] and rate(" D.", True)["initial"]
    assert not rate("D", False)["exact"]
    assert not rate("Dated", True)["initial"]
    assert rate("B", True)["format"] and not rate("E", True)["format"]
    assert not g.grade(dict(status="no_packet"), "D", 4)["complete"]


def test_grouped_bootstrap():
    a = [1, 0, 0, -1, 1]
    b = [0, -1, -1, 0, 1]
    buckets = ["p", "q", "q", "a", "p"]
    targets = g.comparisons(buckets, [a, b])
    ix = np.random.Generator(np.random.PCG64(1200384)).integers(3, size=(10000, 3))
    for column, observed in zip([a, b], targets):
        groups = [[column[i] for i in pair] for pair in ((0, 4), (1, 2), (3,))]
        averages = [np.mean([u for j in trio for u in groups[j]]) for trio in ix]
        assert observed["mean"] == pytest.approx(np.mean(column))
        assert np.allclose(
            [observed["lower"], observed["upper"]], np.percentile(averages, [2.5, 97.5])
        )


def test_mixed_guard():
    with pytest.raises(ValueError):
        z.read("", {}, replay=False)

    def part(route, image, ids):
        return dict(
            view=dict(positions=100, route=route),
            proof=dict(writing="x", planes=[image], ids=ids),
        )

    data = dict(
        inline=[part("inline", "a", 1)],
        front=[part("front", "a", 2)],
        donor=[part("inline", "b", 1)],
    )
    assert z.compatible(data)["changed_image"] == 1
    data["front"][0]["proof"]["planes"] = ["c"]
    with pytest.raises(AssertionError):
        z.compatible(data)
