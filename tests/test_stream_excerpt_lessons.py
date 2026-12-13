from radial.stream_codec import StreamCodec
from radial.stream_shelf import Page
from radial.stream_local_words import lexicon
from research.stream_excerpt_exercises import lessons
from research import stream_edition_data as earlier


def example():
    return Page(
        "例",
        (
            dict(
                head="例",
                title="Unihan",
                source="unihan",
                id="a",
                abridged=[],
                facts={"definition": "example", "Mandarin": "lì"},
            ),
            dict(
                head="例",
                title="Wiktionary glyph origin",
                source="glyph-origin",
                id="b",
                abridged=["glyph origin"],
                facts={"glyph origin": "By analogy. Two strokes. The rest…"},
            ),
            dict(
                head="例",
                title="Hanziyuan",
                source="hanziyuan",
                id="c",
                abridged=[],
                facts={"analysis": "Different source"},
            ),
        ),
        (dict(c="例", stage="oracle"), dict(c="例", stage="seal")),
        "abc",
    )


def test_clipped_fields():
    codec = StreamCodec.load(earlier.CODEC)
    p = example()
    rows = list(lessons(p, codec, True))
    assert sum(x.split == "revised" for x in rows) == 8
    for z in (0, 1):
        q = [x.example for x in rows if x.split in ("meaning", "opening") and x.example.language == z]
        assert len(q) == 2 and q[0].images == q[1].images and q[0].question != q[1].question
        assert q[0].answer.pieces[-1].endswith("example [1]")
        assert q[1].answer.pieces[-1].endswith("Two strokes. [2]")
        assert q[0].answer.pieces[:-1] == q[1].answer.pieces[:-1]
    for x in rows:
        e = x.example
        title, answer = earlier.bind(lexicon(codec), p, e)
        assert codec.decode(list(title.target[:-1])) == "例"
        assert answer.objects == (0, 1)
        assert "Different source" not in str(e.answer.pieces) or e.kind == "field"
        if x.split == "revised":
            assert x.cut and "The rest" not in str(e.answer.pieces)
            actual = [e.images[j]["stage"] for j in e.answer.pieces if isinstance(j, int)]
            assert actual == list(e.used)


def test_english():
    codec = StreamCodec.load(earlier.CODEC)
    p = Page(
        "preview",
        (
            dict(
                head="preview",
                title="Wiktionary formation",
                source="english-formation",
                id="b",
                abridged=[],
                facts={"prefix": "pre-", "parts": "pre- + view", "base": "view"},
            ),
        ),
        (),
        "xy",
    )
    a, b = lessons(p, codec, False)
    assert a.example.language != b.example.language
    assert a.example.answer.pieces != b.example.answer.pieces
    for x in (a, b):
        title, answer = earlier.bind(lexicon(codec), p, x.example)
        assert not answer.objects
        assert codec.decode(list(answer.target[:-1])) == x.example.answer.pieces[0]
