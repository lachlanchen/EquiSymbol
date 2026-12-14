import json
import copy
import pytest
import torch
from radial import stream_written_log as log
from radial.stream_written_cache import CameraCache
from radial import stream_written_page as pages
from radial import stream_visible_reply as pen
from radial.stream_visible_steps import Emission
from test_stream_written_page import Sensor, glyphs, action, tiny


def test_commit_lookup_and_images():
    q = pages.Page.query(glyphs())
    e = Emission(
        (
            action(pen.FIND),
            action(pen.DRAW, value=17),
            action(pen.BREAK),
            action(pen.LIFT, 2, 3),
            action(pen.HALT),
        ),
        "eos",
    )
    a = pages.Answer.render(q, e)
    record = json.loads(json.dumps(log.write(q, a)))
    assert log.read(q, record) == a and a.lookup
    with pytest.raises(ValueError):
        log.read(pages.Page.query(glyphs().take([1, 0])), record)
    with pytest.raises(ValueError):
        log.read(pages.Page.query(glyphs().take([0]), passage=glyphs().take([1])), record)
    for k, v in (
        ("stop", "limit"),
        ("answer", "wrong"),
        ("png", None),
        ("png", "bad"),
        ("extra", "field"),
    ):
        with pytest.raises(ValueError):
            log.read(q, {**record, k: v})
    for i, k, v in [
        (0, "verb", True),
        (1, "offset", 1),
        (1, "ties", 2),
        (3, "begin", 1),
        (3, "end", 99),
        (4, "width", 1),
    ]:
        changed = copy.deepcopy(record)
        changed["trace"][i][k] = v
        with pytest.raises(ValueError):
            log.read(q, changed)


def test_without_a_drawing_and_truncation():
    q = pages.Page.query(glyphs())
    for end, events in (("eos", [action(pen.HALT)]), ("width", []), ("limit", [action(pen.LIFT, 2, 2)])):
        a = pages.Answer.render(q, Emission(tuple(events), end))
        record = log.write(q, a)
        assert record["png"] is None and log.read(q, record) == a
    other = pages.Answer.render(q, Emission((action(pen.DRAW),), "limit"))
    with pytest.raises(ValueError):
        log.read(q, {**record, "png": log.write(q, other)["png"]})


def test_pixel_reuse_and_eviction():
    torch.manual_seed(61)
    eye = Sensor().eval().requires_grad_(False)
    a = pages.Page.query(glyphs())
    b = pages.Page.query(glyphs().take([0]), passage=glyphs())
    cache = CameraCache(eye)
    seen = cache.observe([a, b], "cpu")
    assert cache.info()["measured"] == 2 and cache.info()["within"] == 3
    assert all(torch.equal(x, y) for x, y in zip(seen, pages.observe(eye, [a, b], "cpu"), strict=True))
    again = cache.observe([b, a], "cpu")
    assert cache.info()["hits"] == 2 and torch.equal(again.pixels, seen.pixels.flip(0))
    writer = pages.Writer(eye, tiny().eval())
    assert writer.write_batch([a, b], maximum=6) == cache.write_batch(writer, [a, b], maximum=6)
    with pytest.raises(ValueError):
        cache.write_batch(pages.Writer(Sensor().eval(), tiny().eval()), [b])
    cache.clear()
    assert cache.info()["payload"] == 0 and not cache.data
    small = CameraCache(eye, maximum=1)
    small.observe([a, b], "cpu")
    assert small.info()["evicted"] == 1 and small.info()["items"] == 1
    minimum = CameraCache(eye, capacity=7)
    minimum.observe([a], "cpu")
    assert not minimum.info()["payload"]
    eye.train()
    with pytest.raises(ValueError):
        cache.observe([b], "cpu")
