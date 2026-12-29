from types import SimpleNamespace
from PIL import Image
import numpy as np
import pytest
from research.book_history import seal as proof
from equisymbol.document_eye import history as m, plate_index as p
from radial.stream_folio import Glyph
from radial.stream_routing import orient


def test_dense_inequality():
    symbols = list("人物大中小")
    d = np.array(
        [[0.10, 0.82, 0.05, 0.02, 0.01], [0.015, 0.13, 0.8, 0.04, 0.015]],
        dtype=np.float64,
    )
    rows = [
        dict(
            edition=e,
            page=1,
            record=dict(status="ready", items=[{}]),
            all=m.reduced(symbols, x, limit=2),
            last=m.reduced(symbols, x, limit=2),
        )
        for e, x in zip(["a", "b"], d, strict=True)
    ]
    book = p.Catalog(rows, symbols)
    query = {"weights": {"人": np.nextafter(0.0, 1.0).item(), "大": 0.69, "未": 0.21}}
    tables = proof.exact_data(book, d, "all", query["weights"])
    ans = {
        scope + "_all": book.rank(query, ed)
        for scope, ed in (("own", "a"), ("both", None))
    }
    assert ans["own_all"]["answer"] is None
    ans["both_all"]["packet"] = "b/1"
    assert proof.exact_rank(book.layers["all"], tables, query, ans, "a", "all") == dict(
        intervals=2, results=2, unique=1
    )
    corrupt = d.copy()
    corrupt[1, 2] = 0.0
    with pytest.raises(AssertionError):
        proof.exact_data(book, corrupt, "all", query["weights"])
    ans["both_all"]["packet"] = "a/1"
    with pytest.raises(AssertionError):
        proof.exact_rank(book.layers["all"], tables, query, ans, "a", "all")


@pytest.mark.parametrize("turn", [0, 1, 2, 3])
def test_private_packet(turn):
    picture = Image.fromarray(
        np.arange(128 * 136, dtype=np.uint8).reshape(128, 136), "L"
    )
    plane = orient(picture, turn)

    def cut(box):
        return Glyph.from_image(plane.crop(box), box=box)

    item = SimpleNamespace(
        original=cut((25, 15, 100, 101)), strip=cut((2, 15, 12, 62)), reading="水"
    )
    page = SimpleNamespace(items=(item,), plane=plane, status="ready", turns=turn)
    leaf, info = m.observe(SimpleNamespace(read=lambda _: page), picture)
    reply = m.export(leaf, info, {}, dict(status="ready"))
    checked = proof.verify_page(reply.files, reply.record, info, picture)
    assert (
        checked["pixels"] == 75 * 86
        and checked["captions"] == 1
        and checked["unassigned"] == 1
    )
    with pytest.raises(AssertionError):
        proof.verify_page(
            reply.files | {"history.eqg": b""}, reply.record, info, picture
        )
