"""Threshold arithmetic, receipts, independence of the two layers and UI assembly."""

import sqlite3
import gzip
from struct import pack
import json

import pytest

from equisymbol.coherent_reading import bundle
from research.coherent_reading import grade, emit, site, audit


def mock(english=192, z=150, tc=122, keep=None):
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "create table visits(idx primary key,panel,lang,donor,article,available,hit,yes,show,other)"
    )
    data = []

    def item(k, lng, j, correct, show=True, donor=False, yes=True):
        row = dict(part=k, pid=j // 2, donor=donor, pair=j // 2)
        comp = 1 if k == "tilted" and j == 1 else 0
        data.append(
            dict(
                case=row,
                exact=int(correct),
                available=True,
                show=show,
                f1=float(correct),
                yes=yes,
                tag=lng,
                seconds=0.005,
                companion=comp,
            )
        )
        connection.execute(
            "insert into visits values(?,?,?,?,?,?,?,?,?,?)",
            (len(data), k, lng, donor, j // 2, True, correct, yes, show, comp),
        )

    for lng, hits in (("en", english), ("zh", z), ("tc", tc)):
        for j in range(246 if lng == "tc" else 256):
            item(
                "traditional" if lng == "tc" else "upright",
                lng,
                j,
                j < hits,
                show=keep is None or lng != "en" or j < keep,
            )
    for lng in ("en", "zh"):
        for j in range(96):
            item("tilted", lng, j, j < 29)
    for lng in ("en", "zh", "external"):
        for j in range(256):
            item("support", lng, j, j < 128 and not j % 2, not j % 2, yes=not j % 2)
    for lng in ("en", "sc", "tc"):
        for j in range(16):
            item("museum", lng, j, j < 10)
            item("museum", lng, j, j < 3, donor=True)
    assert len(data) == emit.TOTAL
    ref = dict(
        decision=dict(optional=True),
        panels={
            k: dict(
                tilted=dict(n=96, arms=dict(plain=dict(exact=j), auto=dict(exact=70)))
            )
            for k, j in (("zh", 3), ("en", 0))
        },
    )
    y = grade.report(data, ref, True)
    result, _, n = audit.audit(connection, y, True, True)
    connection.close()
    assert n == emit.TOTAL
    return result


def test_criteria():
    assert mock(keep=164)["optional"]
    assert not mock(keep=163)["optional"]
    assert mock(keep=150)["direct"]
    assert not mock(191)["direct"]
    assert not mock(tc=121)["direct"]


def test_unavailable_counts_as_failure():
    rows = []
    for i in range(256):
        rows.append(
            dict(
                tag="en",
                case=dict(part="support", pair=i // 2),
                available=i != 1,
                yes=i % 2 == 0,
                show=i % 2 == 0,
                exact=int(i % 2 == 0),
                f1=0,
                seconds=1,
            )
        )
    y = grade.mixed(rows)
    assert y["pairs"] == y["declines"] == 127
    assert y["balanced"] == 255 / 256


def test_update_excludes_modified_weights():
    spec = json.dumps({"k": 2}).encode()
    raw = pack("<8sIIII", b"EQLINK01", len(spec), 1, 1, 0) + spec + b"ab"
    data = gzip.compress(raw)
    meta = dict(sha=bundle.digest(data), size=len(data), raw=len(raw))
    config, k, values = bundle.parts(data, meta, b"EQLINK01")
    assert config == {"k": 2} and k == b"a" and values == b"b"
    with pytest.raises(ValueError):
        bundle.parts(data[:-1] + b"K", meta, b"EQLINK01")
    with pytest.raises(ValueError):
        bundle.parts(data, meta, b"---------")
    with pytest.raises(ValueError):
        bundle.editor(data + b"x", meta, True)


@pytest.mark.parametrize("has_support", [True, False])
def test_common_ui(has_support):
    examples = {
        lng: dict(page=b"\x89PNG\r\n\x1a\n", question=b"\x89PNG\r\n\x1a\n")
        for lng in ("en", "zh", "tc")
    }
    spec = dict(file="read-" + 16 * "0" + ".eqm", sha=64 * "0")
    if has_support:
        spec["cut"] = 0.06
    html = site.prepare(spec, b"", "notice", examples)
    assert (b'id="check"' in html) == has_support
    assert b"example-tc" in html and b"EquiSymbol-Pages.html" in html
    assert b"column_shift_px" in html and b"DEMONSTRATIONS_HERE" not in html


def test_export_restores_sorted_json_without_rekeying(monkeypatch):
    from equisymbol.coherent_reading import restore
    import json

    def editor(_, spec, flag):
        return (json.dumps(spec) + str(flag)).encode()

    monkeypatch.setattr(restore, "editor", editor)
    meta = dict(sha="abc", size=16, raw=33, base="old")
    expected = restore.digest(editor(b"", meta, True))
    record = json.loads(json.dumps(meta, sort_keys=True))
    assert restore.digest(editor(b"", record, True)) != expected
    item = (b"", record, True, expected, 0.02)
    assert list(restore.ordered(item)[1]) == list(meta)
    import pytest

    for key in ("sha", "size", "raw", "base", "new"):
        with pytest.raises(ValueError):
            restore.ordered((b"", dict(record, **{key: False}), True, expected, 0.02))
