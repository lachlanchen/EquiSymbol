"""A camera or layout change must not masquerade as a language comparison."""

import gzip
import json
from struct import pack as header
import pytest
from research.row_choices import pack, transfer
from research.row_choices.study import c


def test_only_body_repacked():
    previous = b"eyeold"
    layout = dict(weightSha=c.digest(previous), tensors=[[3, 3, 1], [115, 3, 0]])
    names = json.dumps(layout).encode()
    data = (
        header("<8sIIII", b"EQBOOK01", len(names), 3, 5, len(previous))
        + names
        + b"fooatlas"
        + previous
    )
    entry = gzip.compress(data)
    new = b"eyenew"
    changed = dict(layout, weightSha=c.digest(new))
    packed, spec, start, original = pack.matched(entry, new, changed)
    assert spec["sha"] == c.digest(packed)
    assert spec["raw"] == len(data) and start == 3 and original == previous
    assert gzip.decompress(packed).endswith(b"fooatlas" + new)
    with pytest.raises(AssertionError):
        pack.matched(entry, b"badnew", dict(changed, weightSha=c.digest(b"badnew")))
    with pytest.raises(AssertionError):
        pack.matched(entry, new, dict(changed, tensors=[[3, 3, 1], [116, 3, 0]]))


def test_missing_input_kept(monkeypatch):
    data = [
        dict(
            output=dict(line=i + 1),
            streams={} if i == 2 else dict(input="i", question="q"),
        )
        for i in range(3)
    ]
    monkeypatch.setattr(c, "consume", lambda *args: iter(data))

    class Z:
        def read(self, name):
            assert name == "jobs.jsonl"
            return b'{"mode":"quick"}\n{"mode":"answer"}\n{"mode":"quick"}\n'

    assert list(transfer.inputs(dict(files={transfer.ny.RECORDS: "pin"}), Z())) == [
        (1, "i", "q"),
        (3, None, None),
    ]
