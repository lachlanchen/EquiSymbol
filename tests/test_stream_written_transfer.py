from types import SimpleNamespace
import numpy as np
import pytest
from research import screen_stream_written_transfer as s
from research.reserve_stream_written_transfer import intervals
from radial.stream_codec import USER, ASSISTANT, START, END
from radial.stream_dialogue import ADDRESS, SUPERVISE


def test_intervals():
    p = [dict(question="where", answers=["上"]), dict(question="why", answers=["下"])]
    assert intervals("他下我上", p) == [[3, 4], [1, 2]]
    assert not intervals("上下上", p)
    p[1]["question"] = "上面"
    assert not intervals("上下", p)
    p = [dict(question="first", answers=["abc"]), dict(question="last", answers=["cde"])]
    assert not intervals("abcde", p)


def test_strip_and_match_without_leaking_ignored_tokens():
    codec = s.extend.questions.native_codec()
    literal = "問英語翻譯題" * 10 + "異"
    u = codec.encode(literal)
    old = codec.encode("Z" * 50)

    def block(q):
        return [
            START,
            USER,
            *[x | ADDRESS for x in q],
            END | ADDRESS,
            ASSISTANT,
            *(x | SUPERVISE for x in q),
            END | SUPERVISE,
        ]

    a = block(u)
    b = block(old)
    tokens = np.array(b + a + b + a, dtype="<u2")
    result, n, k = s.split(
        tokens, np.array([len(b), len(b) * 2 + len(a)], dtype="<u4"), np.array([len(a)] * 2, dtype="<u2")
    )
    assert n == 4 and k == 10 and result.tolist() == [START, *u, END] * 4
    with pytest.raises(ValueError):
        s.split(tokens, np.array([2], "<u4"), np.array([len(a)], "<u2"))
    targets = [literal, "Z" * 50, literal[-22:] + literal[:25]]
    scan = s.scan.Screen(targets)
    index = s.scan.pages.Index(codec, [result])
    stats, hits = scan.run(SimpleNamespace(inputs=[result], header=index.header), 0, [])
    assert stats["glyphs"] == len(literal) * 4 and stats["records"] == 4
    assert hits[0, 0] > 0 and not hits[1:, 0].any()
    assert list(scan.confirm(codec, result, hits, targets)) == ["0"]


def test_two_paragraphs_separate_and_sides(monkeypatch):
    from research import enroll_stream_written_transfer as selection
    from radial.stream_folio import Folio, Glyph
    from radial.stream_written_page import Page

    context = "We began in March and stopped in June."
    pair = [
        dict(question="When did we stop?", answers=["June"]),
        dict(question="When did we begin?", answers=["March"]),
    ]
    key = dict(answers=[p["answers"] for p in pair], offsets=intervals(context, pair))
    chunks, order = selection.spans({"context": context}, key)
    assert order == [1, 0] and chunks == ["We began in ", " and stopped in ", "."]

    def render(b):
        return Folio(tuple(Glyph(1, 1, bytes([v]) * 4) for v in b))

    left = Glyph(1, 1, b"xxxx")
    r = Glyph(1, 1, b"yyyy")
    monkeypatch.setattr(selection, "marks", lambda *a: (left, r))
    joint = SimpleNamespace(alphabet=SimpleNamespace(spelling=SimpleNamespace(render=render)))
    req = dict(
        context=context, questions=[p["question"] for p in pair], chunks=chunks, article="", digests=[]
    )
    obs = {key: (q, d) for key, q, d in selection.trials(joint, req)}
    assert len(obs) == 12
    for j in range(2):
        q, page = obs[j, "pictures", 0]
        blank, unchanged = obs[j, "pictures", 1]
        assert blank != q and len(q) == len(blank) and page == unchanged
        assert all(c.text is None for c in Page.query(q, passage=page).cells.cells)
        a = page.cells[len(chunks[0])]
        b = page.cells[len(chunks[0]) + 1 + len(chunks[1])]
        assert (a, b) == (left, r)
        assert obs[j, "exchange", 0][1].cells[len(chunks[0])] == r


def test_exclusion_across_languages():
    from research.enroll_stream_written_transfer import stream

    def paragraph(lang, topic, title, rank):
        return dict(
            language=lang,
            group=topic,
            context="In the garden lived " + title + " many bright years ago",
            question="What was the name of the resident of " + topic + "?",
            rank=rank,
            id=rank,
        )

    codec = s.extend.questions.native_codec()
    names = ["Elm", "Oak", "Pine", "Maple", "Ash"]
    topics = ["north", "south", "north", "east", "west"]
    b = [paragraph("zh" if i < 2 else "en", topics[i], name, str(i)) for i, name in enumerate(names)]
    two = {str(i): dict(answers=[c]) for i, c in enumerate(names)}
    chosen = list(stream([], b, codec, {}, two))
    assert [pair[2]["ids"] for pair in chosen] == [["0", "1"], ["3", "4"]]
