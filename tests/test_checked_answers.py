from itertools import product

import pytest

from equisymbol.visual_dialogue import checked_answers as q


def view(i):
    return dict(
        stop=("close", "stop", "close", "cap")[i],
        visible=("a", "b", "c", "a")[i],
        text=("one", "two", "three", "one")[i],
    )


def test_complete_and_adaptive_over_every_six_cell_grid():
    count = 0
    for tour in product(range(4), repeat=6):
        seen = {
            k: view(i) for k, i in zip(product(q.VIEWS, q.SETTINGS), tour, strict=True)
        }

        def key(m, a):
            return seen[m, a]

        early = q.decide(key)
        full = q.decide(key, full=True)
        winners = [
            i for i in range(3) if all(tour[k : k + 3].count(i) >= 2 for k in (0, 3))
        ]
        assert len(winners) <= 1
        assert full.selected == early.selected
        assert full.status == early.status == ("crossed" if winners else "review")
        assert len(full.calls) == len(set(full.calls)) == 6
        assert len(early.calls) == len(set(early.calls))
        if winners:
            assert 4 <= len(early.calls) <= 6
            assert seen[early.selected] == view(winners[0])
            assert all(
                any(v != r and a != c for v, a in early.matches) for r, c in seen
            )
        else:
            assert not early.matches
        assert not q.decide(key, two_views=False).two_views
        count += 1
    assert count == 4096


def test_review_requires_whole_surfaces_and_literal_readings():
    base = view(0)
    for change in [
        dict(visible="d"),
        dict(text="ONE"),
        dict(text="one "),
        dict(text=" "),
        dict(text=None),
        dict(stop="cap"),
    ]:
        result = q.decide(lambda v, _: base if v == q.VIEWS[0] else (base | change))
        assert result.status == "review"
        assert result.selected is None
        assert len(result.calls) == 4
    saturated = q.decide(lambda v, _: base | dict(stop="cap"))
    assert len(saturated.calls) == 2
    with pytest.raises(ValueError):
        q.decide(lambda *_: base, settings=("a", "a", "b"))
    assert q.decide(lambda *_: base, two_views=False).status == "one_view_only"


def test_pooled_is_not_enough():
    x = q.decide(lambda v, a: view(0 if v == q.VIEWS[0] or a == "original" else 1))
    assert x.status == "review" and len(x.calls) == 5


def test_stop_and_path_can_differ():
    d = q.decide(
        lambda v, a: view(0)
        | dict(feedback=[v, a], stop="stop" if a == "ink" else "close")
    )
    assert len(d.calls) == 4 and d.status == "crossed"
    assert d.selected == ("photograph", "ink")


def test_cli_refuses_existing_result_before_restore(tmp_path):
    from equisymbol.check_answer import main

    with pytest.raises(SystemExit):
        main(["--page", "never-opened", "--text", "Q", "--out", str(tmp_path)])


def test_cli_issues_real_glyphs_only_on_agreement(tmp_path, monkeypatch):
    from types import SimpleNamespace as Obj
    from threading import RLock
    from equisymbol import check_answer as tool
    from equisymbol.visual_dialogue import reading as r
    from radial.ilm.tokens import lexicon
    from equisymbol.visible_reply import Carrier
    from hashlib import sha256
    import json
    from contextlib import contextmanager

    @contextmanager
    def opened(*args):
        yield reader

    class Codec:
        def encode(self, s, **kw):
            return list(s.encode())

        def decode(self, seq, **kw):
            return bytes(seq).decode()

    class Answer:
        def __init__(self, text):
            self.text = text
            self.displayed = Carrier.make(lexicon(), r.spelled(text))

        def record(self):
            return dict(
                stop="close", visible=self.displayed.ink.fingerprint, text=self.text
            )

    class Mock:
        about = dict(arm="original", parameters=20)
        lock = RLock()
        proc = Obj(tokenizer=Codec())
        disagree = False
        compose = staticmethod(r.take)
        inspect = staticmethod(r.take)

        def photograph(self, q, *, page, sight, limit):
            assert limit == 32 and q.spelling().endswith("phrase.")
            mark = "周末" if (sight or not self.disagree) else "Friday"
            return Obj(
                answer=Answer(mark),
                turn=Obj(
                    page=page,
                    question=q,
                    lexical=not sight,
                    result=Obj(prompt_positions=5),
                ),
            )

    reader = Mock()
    monkeypatch.setattr(tool.app, "opened", opened)
    monkeypatch.setattr(tool.app, "restore", lambda *_: (None, None))
    source = tmp_path / "guide.eqg"
    source.write_bytes(Answer("周末安排").displayed.payload)
    for label, diff in (("issue", False), ("check", True)):
        reader.disagree = diff
        folder = tmp_path / label
        tool.main(["--page", str(source), "--text", "When?", "--out", str(folder)])
        data = json.loads((folder / "reply.json").read_bytes())
        assert all(
            sha256((folder / name).read_bytes()).hexdigest() == pin
            for name, pin in data["files"].items()
        )
        assert len(data["calls"]) == 4
        if diff:
            assert data["status"] == "review" and not (folder / "answer.eqg").exists()
            assert data["text"] is None
        else:
            assert data["status"] == "crossed"
            assert (
                r.take(r.opaque((folder / "answer.eqg").read_bytes())).spelling()
                == "周末"
            )
