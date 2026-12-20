import pytest
from io import BytesIO
from PIL import Image
from research.paired_fields import sources as m


class Codec:
    @staticmethod
    def encode(v):
        return tuple(v.encode())


def example(i):
    return dict(key=str(i), rgb=str(i), fields=[str(i), str(1000 + i)])


def test_form_selection():
    t = [example(k) for k in range(8)]
    s = [dict(key=str(k), rgb=str(k)) for k in (7, 8, 9, 8)]
    a, h, r = m.receipt_plan(t, s, Codec, n=6)
    assert r["counts"]["test_duplicates"] == 1 and r["counts"]["exact_overlap"] == 1
    assert len(h) == 2 and h[0]["key"] == h[1]["key"] and h[0]["lang"] != h[1]["lang"]
    assert len({v["rgb"] for p in h for v in p["images"]} | {r["left"]["rgb"]}) == 3
    assert len({tuple(sorted(v["rgb"] for v in p["images"])) for p in a}) == 6
    assert not any(v["rgb"] == "7" for p in a for v in p["images"])
    assert (a, h, r) == m.receipt_plan(t, s, Codec, n=6)
    with pytest.raises(ValueError):
        m.receipt_plan(t[:2], s, Codec, n=2)


def test_answers_cannot_use_ambiguous_four():
    assert m.valid(["3", "02.02.80"], Codec, True)
    assert not m.valid(["7", "  "], Codec, True)
    assert not m.valid(["7", "none"], Codec, True)
    assert not m.separate(dict(fields=["１", "second"]), dict(fields=["1", "last"]))
    assert m.separate(example(3), example(4))


def test_same_pixels():
    def save(w, h, level):
        im = Image.new("RGB", (w, h), "white")
        buf = BytesIO()
        im.save(buf, format="PNG", compress_level=level)
        return m.physical(buf.getvalue())

    assert save(16, 4, 0) == save(16, 4, 9) != save(4, 16, 9)


def test_no_test_labels(monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    class Sample:
        def __init__(self, *args):
            self.metadata = type("Header", (), dict(num_rows=1))

        def iter_batches(self, **kw):
            assert kw["columns"] == ["image", "key"]
            yield pa.RecordBatch.from_pylist(
                [dict(image={"bytes": b"scan"}, key="test")]
            )

    monkeypatch.setattr(m.download, "corpus", lambda k: k)
    monkeypatch.setattr(pq, "ParquetFile", Sample)
    [(item, b)] = list(m.records("test"))
    assert "fields" not in item and b == b"scan"
    with pytest.raises(ValueError):
        list(m.passages("references"))
