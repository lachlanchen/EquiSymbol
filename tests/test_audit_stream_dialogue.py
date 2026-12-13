import json
from types import SimpleNamespace
from itertools import product
from radial.stream_codec import END, V
from radial.stream_foreign_words import FIRST, CLOSE
from radial.stream_folio import Folio, Glyph
from research import audit_stream_dialogue as audit
from research import grade_stream_dialogue as original


def test_independent_surfaces():
    native, second = audit.producer.compare.lexicons()
    bank = Folio(tuple(Glyph(1, 1, bytes([i + 4, 20, 39, 255])) for i in range(3)))
    for who in audit.producer.ARMS:
        joint = native if who == "native" else second
        start, end = (V, END) if joint is native else (FIRST, CLOSE)

        def check(tokens):
            record = dict(stop="eos" if tokens[-1] == end else "cap", actions=tokens)
            first = json.loads(json.dumps(original.material(who, record, bank, native, second)))
            replica = audit.reconstruct(record, who, joint, bank.cells)
            assert replica == {k: first[k] for k in replica}

        p = list(joint.alphabet.encode("草 cǎo \ufffc "))
        check([end])
        check([joint.alphabet.words.index(b"\xf0"), end])
        check(p)
        if who == "handles":
            for suffix in ("[G1-G2][G3]", "[G11] [G3-G1]", "[G3][G1][G3]"):
                check(p + list(joint.alphabet.encode(suffix)) + [end])
        else:
            check(p + [start + 2, start, start + 2, end])


def test_order_tone_and_quotation_on_both_ends():
    bank = dict(pronunciation="cǎo", head="草", order=[0, 2], images=list("ABC"), record="source")
    phrase = "synthetic test phrase"
    src = SimpleNamespace(text=phrase, field="analysis", section=1)
    page = SimpleNamespace(
        head="草",
        sections=[
            dict(head="草", source="hanziyuan", facts={"analysis": phrase}, abridged=[]),
            dict(head="草", source="make-me-a-hanzi", facts={"hint": "a hint"}, abridged=[]),
        ],
    )
    for name, layout, reverse, link, word, images in product(
        ("handles", "direct"),
        ("intact", "reverse", "substitute"),
        (False, True),
        (None, dict(key="小", record="wrong")),
        (
            "草 ca\u030co synthetic test phrase [1]",
            "文字 [1] synthetic test phrase.",
            "草 cǎo a hint [2]",
            "草 cǎo [2] a hinted",
            "草 cǎo [G1]",
            "草 cǎo [1] synthetic test phrase",
        ),
        ("CA", "AC", "BA", "AB", "", "CAA"),
    ):
        query = dict(reverse=reverse, arm=name, layout=layout)
        answer = dict(images=list(images), raw=word, projection=word, stop="eos", valid=True)
        p = audit.grade(query, answer, bank, link, [("analysis", 1, phrase), ("hint", 2, "a hint")])
        q = original.score(name, layout, query, (bank, page, src), answer, link)
        assert p == q
