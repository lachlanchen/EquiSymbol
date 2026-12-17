from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pytest
from . import project


def test_locations_and_semantic_absence():
    z = project.sites
    assert z(dict(sites=[], absent=True)) == [-1]
    assert z(dict(sites=[[0, 96], [1, 97], [96, 97]], absent=False, passage="x" * 97)) == [95, 191, 9216]
    for absent, s in ((False, []), (True, [[0, 1]]), (False, [[0, 97]]), (False, [[0, 1], [0, 1]])):
        with pytest.raises(ValueError):
            z(dict(sites=s, absent=absent, passage="x" * 97))


def test_physical_keys_and_adjoining_outcomes():
    source = [
        dict(language=lang, question=q, passage=p, absent=not s, sites=s)
        for lang, q, p, s in [
            ("en", "a", "ba", [[1, 2]]),
            ("zh", "木木", "心", []),
            ("en", "b", "bba", [[0, 1], [1, 2]]),
        ]
    ]
    mapping = {ord(c): i + 1 for i, c in enumerate("ab木心")}
    with TemporaryDirectory() as temp:
        f = Path(temp) / "data"
        summary = project.encode(f, source, mapping)
        assert summary["labels"] == 4 and summary["positions"] == 10
        assert np.fromfile(f / "sites", "<i4").tolist() == [96, -1, 0, 96]
        assert np.fromfile(f / "keys", "<u2").tolist() == [1, 2, 1, 3, 3, 4, 2, 2, 2, 1]
        assert np.fromfile(f / "index", project.corpus.FORMAT)["address"].tolist() == [0, 1, 2]
        run = np.fromfile(f / "layout", "u1").reshape(10, -1)
        assert run.shape == (10, 18)
        assert run[2, 8:].sum() > 0 and run[5, 8:].sum() == 0
