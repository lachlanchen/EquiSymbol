import numpy as np
from PIL import Image
from equisymbol import bind_word
from equisymbol.visual_dialogue import word_binding as w, binding_eyes as v, reading
from research.word_binding import study as s, score, recount, product
from radial.ilm.tokens import Pieces, vocabulary
from radial.stream_folio import png


def test_intervals_and_gates():
    rows = []
    for i in range(10):
        views = {}
        for name in s.VIEWS:
            data = {}
            for k in s.MODES + score.BASES:
                found = (
                    0.9
                    if name == "intact" and (k in ("binding", "distribution") or i == 3)
                    else 0.25
                )
                data[k] = score.outcome(found, i % 2 == 1, True)
            views[name] = data
        rows.append(dict(image=str(i // 2), views=views, best=0.9))
    independent = recount.intervals(rows)
    a = score.intervals(rows)
    assert len(a) == 44
    for case, t in a.items():
        for k in t:
            np.testing.assert_allclose(t[k], independent[case][k], atol=1.0e-10)
    assert score.group(rows) == recount.summarise(rows)
    both = score.decision(a, dict(arms={"binding": dict(own=2, reversed=1)}))
    assert all(both.values())


def test_intervention():
    q = "Where is the shuttle?"
    text = reading.take(q)
    for image in (
        q,
        Pieces.native(vocabulary().encode(q)),
        png(text.picture()),
        text.glyphs,
    ):
        assert bind_word.print_request(image).tobytes() == text.picture().tobytes()


def test_application(tmp_path):
    from equisymbol.visual_dialogue.word_vision import build

    eyes = v.Optics(build("detector").eval(), build("matcher").eval(), "cpu")
    net = bind_word.Reader(eyes, w.Choice().eval(), {})
    photo = Image.new("RGB", (98, 24), "white")
    photo.paste("green", (3, 8, 55, 14))
    view = net.open(photo)
    answer = view.ask("What is the place?", explain=True)
    out = tmp_path / "check"
    assert answer.save(out) == product.original(out, photo)
    assert view.ask("What is the place?").box == answer.box
    again = net.ask("How many?", page=answer.glyphs)
    assert len(again.glyphs.ink.cells) == 1
