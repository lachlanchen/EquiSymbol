import torch
import pytest
from types import SimpleNamespace
from research import replay_stream_written_state as view
from test_stream_written_page import Sensor, glyphs, tiny, page, pen


def example(verb):
    torch.manual_seed(4912)
    net = tiny().eval()
    net.choose.weight.data.zero_()
    net.choose.bias.data.zero_()
    net.choose.bias.data[verb] = 21
    w = page.Writer(Sensor().eval().requires_grad_(False), net)
    p = page.Page.query(glyphs().strip_labels(), passage=glyphs().strip_labels())
    return w, p


@pytest.mark.parametrize("verb,role", [(pen.DRAW, "draw"), (pen.LIFT, "lift"), (pen.HALT, "end")])
@torch.inference_mode()
def test_replay(verb, role):
    w, p = example(verb)
    cache = view.optical.CameraCache(w.camera)
    with view.no_names():
        a = w.write(p, maximum=4)
        probe, sample = view.public_prompt(
            "transfer", SimpleNamespace(uid="trial", page=p, limit=4), a, w, cache
        )
        assert probe["gpu"]["exact"] and probe["all"]["exact"]
        if role != "end":
            assert len(probe["probes"]) == 1 and probe["probes"][role]["white"]["ink"] > 0
            assert probe["probes"][role]["reset"]["total_variation"] == 0
        assert view.summarize([probe])["total"] == 1
        assert view.same_output(sample, view.plan.app.answer_info(a), a.parts)
        with pytest.raises(AssertionError):
            view.plan.app.lexicon()


@torch.inference_mode()
def test_reversed_interior():
    w, p = example(pen.DRAW)
    x, y = glyphs().strip_labels().cells
    orig = page.Fragment(view.Folio((x, x, y, y)))
    perm = view.permute(orig)
    assert orig != perm
    u = page.feedback(w.camera, (orig,), view.CPU)
    v = page.feedback(w.camera, (perm,), view.CPU)
    assert all(torch.equal(s, t) for s, t in zip(u, v, strict=True))
    assert view.export((page.FIND, orig))[0] == (page.FIND, orig)
