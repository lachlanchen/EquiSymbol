from dataclasses import replace
from itertools import product

import orjson
import pytest
from radial.stream_aliases import sizes, encode, recover, export, restore, bind, separate
from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_folio import Folio
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_visible import Visible, INDEX
from radial.stream_outlines import PREFIX


@pytest.fixture(scope="module")
def lens():
    if not INDEX.exists() or any(
        not (PREFIX / r["path"]).exists() for r in orjson.loads(INDEX.read_bytes())["faces"]
    ):
        pytest.skip("Requires installed outline package")
    return Visible.load(
        Joint(
            Alphabet.native(Spellings(Tiles.load()), StreamCodec.load(INDEX.parents[1] / "bytes.json"))
        )
    )


@pytest.mark.parametrize("bases", [(), (1,) * 99, (2, 2, 3, 3, 3), (4, 4, 4, 4), (3, 5, 2)])
def test_enumeration(bases):
    for k, v in enumerate(product(*map(range, bases))):
        b = encode(bases, v)
        assert int.from_bytes(b, "big") == k
        assert recover(bases, b) == v
    assert sizes(bases) == (k + 1, k.bit_length(), len(b))
    with pytest.raises(ValueError):
        recover(bases, b"\x00" + b)
    if k + 1 < 256 ** len(b):
        with pytest.raises(ValueError):
            recover(bases, (k + 1).to_bytes(len(b), "big"))


def test_wrong_rank():
    for base, idx in [(1, 1), (2, -1), (0, 0), (1, True), (True, 0), (100, 4)]:
        with pytest.raises(ValueError):
            encode((base,), (idx,))


def test_same_outline_and_different_codes(lens):
    a = export(lens, "AΑА水⽔")
    b = export(lens, "АΑA⽔水")
    assert a.rank != b.rank
    assert a.displayed.archive() == b.displayed.archive()
    assert a.displayed.reading.project() == "\ufffc" * 5
    assert a.bits == 7 and len(a.rank) == 1
    for obj in (a, b):
        received = restore(lens, obj.archive())
        assert received.lexical.words == obj.lexical.words
        assert received.original.project() == obj.original.project()
        assert received.archive() == obj.archive()
        assert received.displayed.visual.fingerprint == obj.displayed.visual.fingerprint


def test_plain_letter_does_not_consume_side_bits(lens):
    for t in ("", "𒀭", "𒀭 𓁹\n𡚾\ue123"):
        packed = export(lens, t)
        assert packed.rank == b"" and packed.bits == 0
        assert restore(lens, packed.archive()).original.project() == t


def test_untrusted_same_shape_remains_an_image(lens):
    drawn = lens.eyes.isolated("A")
    a = Folio((replace(drawn, text="A", suggested="Α"), lens.joint.alphabet.spelling.cell("А")))
    sent = export(lens, a)
    assert sent.mixed
    raw = restore(lens, sent.archive())
    assert raw.original.project() == "\ufffcА"
    assert raw.original.cells[0].rgba == drawn.rgba
    assert raw.displayed.reading.project() == "\ufffc\ufffc"
    assert lens.joint.read(raw.lexical).objects == ((0, 0),)


def test_damaged_rank_and_invalid_mode(lens):
    p = export(lens, "A")
    buf = p.archive()
    payload, _, _ = separate(buf)
    for broken in (
        buf[:-1],
        buf + b"\0",
        buf[:-1] + bytes([buf[-1] ^ 1]),
        bind(payload, b"\xff", False),
        bind(payload, b"\0", True),
        bind(payload, b"\0\0", False),
    ):
        with pytest.raises(ValueError):
            restore(lens, broken)


def test_automatic_policy_can_be_audited_after_projection(lens):
    from threading import RLock
    from types import SimpleNamespace as NS
    from PIL import Image
    from radial.stream_capture import Capture
    from radial.stream_uncoded import KeepInk
    from radial.stream_unified import Query

    agent = NS(
        guard=RLock(),
        joint=lens.joint,
        model=NS(camera=NS(reader=NS(emit=lambda x, source: NS(text=x)))),
    )
    policy = KeepInk(agent, 0.90)
    im = Image.new("RGBA", (13, 16), (26, 43, 85, 22))
    first = Capture(NS(sign=NS(score=0.89)), lens.inspect("天").visual, "camera", im, im)
    second = replace(first, view=NS(sign=NS(score=0.90)))
    q = Query(first, second, (("甲", "乙"),), ({}, {"foo": 1}))
    r, review = policy.apply(q)
    assert r.question is second and r.history == q.history and r.carriers[1] == q.carriers[1]
    assert r.seen.view.text == "\ufffc" and r.seen.folio.cells[0].rgba == im.tobytes()
    assert not review[0].assigned and review[1].assigned
    assert r.carriers[0]["objects"] == ((0, 0),)
    with pytest.raises(ValueError, match="verified stream"):
        policy.apply(replace(q, carriers=({},)))


def test_browser_exports_author_choices_separately(lens):
    from types import SimpleNamespace as NS
    from radial.stream_desk import Desk, packet
    from radial.stream_exchange import loads
    from base64 import b64decode

    agent = NS(joint=lens.joint, model=NS())
    desk = Desk(agent, {"id": "fixture"}, books=False, outlines=lens)
    stream = packet(lens.joint, Folio.typed("水⽔ΑАA", lens.joint.alphabet.spelling.tiles))
    replies = []
    desk.handle(dict(op="spellings", input=dict(eqg=stream["eqg"])), replies.append)
    desk.handle(dict(op="unpack", eqh=replies[0]["eqh"]), replies.append)
    assert replies[1]["info"] == replies[0]["info"] and replies[0]["info"]["choice_bits"] == 7
    a = loads(b64decode(replies[1]["eqg"]), lens.joint)
    assert lens.joint.read(a).cells.project() == "\ufffc" * 5
    assert replies[1]["spelling"] == stream["eqg"]
