import pytest
import torch
from dataclasses import replace
from PIL import Image
from radial.stream_entrance import Run, Request, Insert, VisualDecoder
from radial.stream_batch import Parallel
from radial.stream_codec import START, USER, ASSISTANT, END, LIMIT
from radial.stream_folio import Glyph, Folio
from radial.stream_language import StreamLM, LanguageConfig


class Codec:
    @staticmethod
    def encode(txt):
        return list(txt.encode())

    @staticmethod
    def decode(ids, errors="strict"):
        return "".join(chr(i) for i in ids)


class Alphabet:
    words = range(LIMIT)

    def __init__(self):
        self.calls = []

    def feedback(self, i):
        self.calls.append(i)
        return i


def small():
    torch.manual_seed(1984)
    cfg = LanguageConfig(width=8, heads=2, kv=1, hidden=10, depth=1, context=40)
    model = StreamLM(cfg).eval().requires_grad_(False)
    glyph = Glyph.from_image(Image.new("L", (11, 7), 201))
    s = Run(Folio((glyph,) * 3), (1, 0, 2), (21, 22, 23), model.dic()[[21, 22, 23]])
    return model, s


def test_counts_without_names():
    _, s = small()
    assert s.owners() == ((0, 0), (2, 0), (2, 1))
    assert len(s.pictures) == 3
    with pytest.raises(ValueError):
        replace(s, counts=(1, 4, -2))
    with pytest.raises(ValueError):
        replace(s, top=(21, 22, USER))
    with pytest.raises(ValueError):
        replace(s, counts=(0, 3))


def test_long_side_clips_including_partial_and_keeps_roles():
    _, s = small()
    x = Request.assemble(("a", s, "x", s, "y"), Codec, "mean", 4, context=14)
    assert x.lost == 3 and [v.left for v in x.clips] == [2, 4]
    assert [len(v.vectors) for v in x.clips] == [1, 3]
    assert torch.equal(x.clips[0].vectors, s.mean[2:])
    assert x.prompt.ids == (START, USER, 0, 120, 0, 0, 0, 121, END, ASSISTANT)
    y = Request.assemble((s, s), Codec, "mean", 4, context=9)
    assert y.lost == 5 and len(y.clips) == 1 and len(y.clips[0].vectors) == 1
    assert len(s.pictures) == 3


def test_batch_exact_and_actual_mean_injection():
    model, s = small()
    alpha = Alphabet()
    engine = VisualDecoder(model, Codec, alpha)
    baseline = Parallel(model, Codec)
    frames = [(s, "b", s), ("ab", s), ("abc",), ("a",)]
    hard = [Request.assemble(x, Codec, "hard", 5) for x in frames]
    continuous = [Request.assemble(x, Codec, "mean", 5) for x in frames]
    standard = baseline.many([x.prompt for x in hard], limit=5)
    assert standard == engine.group(hard, 5) == engine.group(continuous, 5)
    assert alpha.calls and all(v.ids[-1] in alpha.calls for v in standard)
    change = replace(s, top=(99, 100, 101))
    assert standard == engine.group(
        [Request.assemble((change, "b", s), Codec, "mean", 5), *continuous[1:]], 5
    )
    mix = s.mean.clone()
    mix[0] = (mix[0] + model.dic()[532]) / 2
    shifted = Request.assemble((replace(s, mean=mix), "b", s), Codec, "mean", 5)
    # A real change to the continuous vector alters the raw model likelihood.
    after = engine.group([shifted, *continuous[1:]], 5)
    assert standard[0].trace[0].logp != after[0].trace[0].logp
    assert standard[1:] == after[1:]


def test_insertion_guards_reset_on_rejection():
    model, s = small()
    engine = VisualDecoder(model, Codec, Alphabet())
    valid = Request.assemble((s,), Codec, "mean", 2)
    for position in (-1, 1, 3):
        with pytest.raises(ValueError):
            engine.group([replace(valid, clips=(Insert(position, s.mean),))], 2)
    assert engine.group([valid], 2)
