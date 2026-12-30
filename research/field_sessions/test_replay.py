from types import SimpleNamespace
from hashlib import sha256

from equisymbol import field
from research.one_field.test_field_system import shape
from . import run
from .audit import signature, tally


class Page:
    camera = "scan"

    def __init__(self, label=False, shift=False):
        self.label = label
        self.shift = shift
        self.orig = field.Folio((shape().anonymous(),))
        self.read = field.Folio((shape().anonymous(),))

    def __len__(self):
        return 1

    def slice(self, i, j, original=False):
        assert i == 0 and j == 1
        return self.orig if original else self.read

    def ask(self, q):
        return dict(
            start=0,
            end=1,
            status="ok",
            stop="interval",
            visual=self.read,
            original=self.orig,
            text="X" if self.label else field.UNKNOWN,
            unknown=[] if self.label else [0],
            locations=[[2 + int(self.shift and not isinstance(q, str)), 1, 3, 5]],
            probability=0.29,
        )


def call(page, tmp, monkeypatch):
    monkeypatch.setattr(run, "PRIVATE", tmp)
    model = SimpleNamespace(open=lambda _: page)
    answer = page.ask("X")
    for k in ("visual", "original"):
        answer[k] = signature(answer[k])
    return run.process(
        model,
        "sample",
        0,
        sha256(b"page").hexdigest(),
        b"page",
        "X",
        dict(camera="scan", **answer),
        True,
    )


def test_unnamed_remains_physical(tmp_path, monkeypatch):
    row = call(Page(), tmp_path, monkeypatch)
    for v in tally([row]).values():
        assert v["certified"] == v["anonymous_answer"] == 1
    assert not any(k.endswith("walsh") for k in row["artifacts"])


def test_same_spelling_but_location_changed(tmp_path, monkeypatch):
    row = call(Page(True, True), tmp_path, monkeypatch)
    x = tally([row])
    assert x["initial"]["certified"] == x["repeat"]["certified"] == 1
    assert x["anonymous"]["certified"] == 0 and row["anonymous"]["different"] == [
        "locations"
    ]
    assert sum(k.endswith(".walsh") for k in row["artifacts"]) == 3


def test_input_failure_is_not_a_match():
    def closed(_):
        raise ValueError("missing page")

    row = run.process(
        SimpleNamespace(open=closed),
        "a",
        0,
        sha256(b"").hexdigest(),
        b"",
        "X",
        {},
        False,
    )
    for v in tally([row]).values():
        assert v["certified"] == 0 and v["failed"] == 1
