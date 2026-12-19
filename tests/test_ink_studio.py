"""Verify the local writer protocol with an explicit, test-only identity operation."""

import json
import threading
from urllib import request, error

import pytest
from equisymbol import ink_studio as desk, lightbox, pipeline, vision
from radial.ilm.language import Lens, Reply
from radial.stream_written_page import Reading


class Identity(vision.VisualInput):
    """A single lifted interval tests byte preservation without trained assets."""

    def __init__(self):
        super().__init__(match=False)

    def __call__(self, question, *, source, history, maximum, pictures_only):
        tape = question.working.visual
        self.seen = history
        n = len(tape)
        trace = dict(
            events=[dict(width=n, logp=0.0)],
            lookup=False,
            boundaries={"format": "ink-events/1", "events": [n]},
        )
        if not pictures_only:
            trace["reading"] = Reading((None,) * n, (None,) * n, ("original",) * n)
        marks = tuple(
            dict(step=0, action="lift", field="question", position=j) for j in range(n)
        )
        return pipeline.Response(
            question, source, Reply(tape, Lens((None,) * n), "eos", marks, trace=trace)
        )


def device():
    return desk.Workspace(
        None, dict(entries=0, weights="fixture"), restore=lambda _: Identity()
    )


def prompt(**kw):
    return dict(op="ink.write", question=[{"text": "书 "}, {"text": "Ink"}]) | kw


def test_single_lift_and_new_prompt():
    w = device()
    assert w.submit({"op": "ink.info"})["entries"] == 0 and "pen" not in w.__dict__
    r = w.submit(prompt())
    assert r["answer"]["count"] == len(r["citations"]) == 5
    assert r["resume"]["events"] == (5,)
    frames = [r["files"][name]["data"] for name in r["resume"]["frames"]]
    view = w.submit(prompt(op="ink.view", question=[dict(frames=frames)]))
    assert view["question"]["working"]["fingerprint"] == r["answer"]["fingerprint"]
    pre = dict(frames=frames, events=[5], through=1)
    edit = dict(field="history", position=0, mark={"text": "纸"})
    new = w.submit(prompt(history=pre, edits=[edit], spelling=False))
    assert "spelling" not in new and len(w.pen.seen.visual) == 5
    assert new["feedback"]["fingerprint"] != r["answer"]["fingerprint"]
    assert new["resume"]["events"] == (5, 5) and new["resume"]["count"] == 10
    assert (
        w.submit(prompt(history=pre))["feedback"]["fingerprint"]
        == r["answer"]["fingerprint"]
    )
    with pytest.raises(ValueError):
        w.submit(prompt(history=pre | dict(events=[4])))
    with pytest.raises(ValueError):
        w.submit(prompt(history=pre | dict(through=2)))


def test_no_text_when_spelling_disabled_and_intervention_undo():
    w = device()
    ordinary = w.submit(prompt(spelling=False, source=[dict(text="我")]))
    patch = dict(field="question", position=1, mark=dict(text="字"))
    r = w.submit(prompt(edits=[patch], spelling=False))
    assert r["citations"][1]["emitted"] != r["citations"][1]["observed"]
    assert r["question"]["original"] == ordinary["question"]["original"]
    assert r["answer"] != ordinary["answer"] and "spelling" not in ordinary
    assert w.submit(prompt())["answer"] == ordinary["answer"]


@pytest.mark.parametrize(
    "bad",
    [
        dict(question=[]),
        dict(maximum=False),
        dict(maximum=257),
        dict(spelling=1),
        dict(history={}),
        dict(hidden="data"),
        dict(question=[{"text": "x", "image": "y"}]),
        dict(edits=[dict(field="question", position=-1, mark={"text": "人"})]),
    ],
)
def test_reject(bad):
    with pytest.raises(ValueError):
        device().submit(prompt(**bad))


def test_service():
    with desk.attach(lightbox.Local(device())) as server:
        t = threading.Thread(target=server.serve_forever)
        t.start()
        try:
            for route in ("/write", "/write.css", "/write.js"):
                with request.urlopen(server.url + route, timeout=4) as resp:
                    assert (
                        resp.status == 200
                        and resp.headers["Cache-Control"] == "no-store"
                    )
            data = json.dumps(prompt()).encode()
            for origin in ("https://example.invalid", server.url):
                req = request.Request(
                    server.url + "/page",
                    data,
                    {"Origin": origin, "Content-Type": "application/json"},
                )
                if origin != server.url:
                    with pytest.raises(error.HTTPError) as err:
                        request.urlopen(req, timeout=5)
                    assert err.value.code == 403
                else:
                    with request.urlopen(req, timeout=5) as r:
                        assert json.load(r)["resume"]["events"] == [5]
        finally:
            server.shutdown()
            t.join()
