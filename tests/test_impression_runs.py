import numpy as np
from PIL import Image
from zipfile import ZipFile
from radial import quote_impression as cli
from radial.stream_folio import Folio, Glyph
from radial.stream_glance_cpu import decode
from research import verify_stream_impression_runs as verify
from research import emit_stream_impression_runs as emit
from research import grade_stream_impression_runs as grade


def test_independent_dfa():
    rng = np.random.Generator(np.random.PCG64(11161))
    for t in range(80):
        size = 1 + t % 4
        q = rng.integers(0, size, 1 + t % 22)
        a = rng.integers(0, size, 1 + t % 43)
        b = rng.integers(0, size, len(a))
        p = rng.random(len(a))
        assert verify.check(q, a, b, p)["error"] < 1e-11
    for unit in ("a", "ba", "aca", "abcd", "abcac", "abcdefg"):
        verify.check((unit * 16)[:19], (unit * 32)[:32], "b" * 32, [0.02] * 32)


def test_answer_pixels(tmp_path):
    forms = Folio(
        tuple(
            Glyph.from_image(Image.new("RGB", (24, j), (i, 40, i)))
            for j, i in zip(range(13, 38), range(77, 102))
        )
    )
    scores = np.full((len(forms), 96), -1.0, "f")
    scores[7, 10] = 2.0
    answer = decode(scores, forms)
    files = cli.output(answer, False)
    assert cli.unpack(files["answer.html"]) == forms.take(range(7, 18))
    seen = set()
    f = tmp_path / "answer.zip"
    with ZipFile(f, "x") as z:
        first = emit.render(z, seen, answer)
        assert emit.render(z, seen, answer) == first
    used = set()
    with ZipFile(f) as z:
        assert grade.restore(z, first, used) == answer.pictures
        assert set(z.namelist()) == seen == used


def test_count():
    rng = np.random.default_rng(896)
    rows = []
    for family in range(13):
        for kind in ["clean", "noisy"]:
            for j in range(2):
                responses = {k: dict(covered=rng.random() < 0.5, strict=False) for k in grade.KEYS}
                rows.append(
                    dict(
                        responses=responses,
                        possible=True,
                        strict=False,
                        edition=kind,
                        family=family,
                        language="en",
                        disagreement=dict.fromkeys(emit.METHODS, True),
                        difference=dict(fields=1, maximum=0.1),
                    )
                )
    table = {"both": grade.summarize(rows, 4)}
    for k in ("clean", "noisy"):
        table[k] = grade.summarize([r for r in rows if r["edition"] == k], 2)
    assert verify.verify_draws(rows, dict(results=dict(en=table))) == 30
