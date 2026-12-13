from __future__ import annotations
from dataclasses import replace
from types import SimpleNamespace
from threading import RLock

from PIL import Image
import pytest

from radial.stream_dialogue_binding import display
from radial.stream_exchange import dumps, loads
from radial.stream_folio import Folio, Glyph, png
from radial.stream_illustrated_writer import Consultation
from radial.stream_joint_consultation import ConsultationWriter, save
from radial.stream_local_words import realize
from radial.stream_selection_base import lexicon
from radial.stream_shelf import Page
from radial.stream_visible_decode import Reply
from research.stream_illustrated_inventory import select
from research.stream_joint_questions import Edition, periods, questions


class Catalogue:
    def __init__(self):
        self.page = Page(
            "文",
            (),
            tuple(dict(c="文", stage=s, sha=str(i)) for i, s in enumerate(("oracle", "bronze", "seal"))),
            "group",
        )

    def lookup(self, heading, field="entry"):
        return self.page if heading == "文" else None

    def picture(self, item):
        return png(Image.new("RGBA", (10, 17), (17, 10, int(item["sha"]) * 60, 184)))


class Machine:
    def __init__(self, joint):
        self.joint = joint
        self.model = SimpleNamespace(shelf=Catalogue())
        self.guard = RLock()

    def see(self, q, question=None, history=()):
        if isinstance(q, str):
            q = self.joint.alphabet.spelling.render(q.encode())
        return SimpleNamespace(
            seen=SimpleNamespace(folio=q, view=SimpleNamespace(text=q.project())),
            question=question,
            history=history,
        )


@pytest.fixture(scope="module")
def joint():
    return lexicon()[1]


def test_new_images_do_not_change_catalogue():
    lib = Catalogue()
    item = Edition.__new__(Edition)
    item.sources = [lib]
    item.extra = {"文": [dict(c="文", stage="seal", sha="4")]}
    assert item.lookup("文").pictures[0]["sha"] == "4"
    assert len(lib.page.pictures) == 3 and item.lookup("字") is None
    item.extra = {"文": [dict(c="士", stage="seal", sha="4")]}
    with pytest.raises(ValueError):
        item.lookup("文")


def test_query_forms_and_screen():
    page = Catalogue().page
    o = periods("文", page.pictures)
    rows = [r for i in range(4) for r in questions(i, "文", page.pictures, o)]
    assert len({r["sha"] for r in rows}) == 16
    assert [r["example"] for r in rows] == list(range(16))

    def entry(k, g, d, p):
        return dict(head=k, rank=k, family=g, images=list(d), planes=list(p))

    winners, count = select(
        [
            entry("b", "1", "aa", "45"),
            entry("c", "0", "df", "32"),
            entry("a", "0", "bc", "01"),
            entry("f", "5", "xy", "01"),
            entry("g", "6", "bx", "34"),
            entry("h", "7", "xy", "34"),
        ]
    )
    assert [a["head"] for a in winners] == ["a", "h"]
    assert count["alias"] == 1 and count["shared"] == 2 and count["repeat"] == 1


def simulation(joint, expected):
    agent = Machine(joint)
    log = []

    def ask(req):
        log.append(req.seen.view.text)
        return Consultation(
            SimpleNamespace(trace=lambda: {}), expected, agent.model.shelf.lookup(expected)
        )

    def render(source, query=None, **kw):
        saved, _ = joint.transfer(source)
        ink = Folio(tuple(saved.cells.cells[j] for j, _ in saved.objects))
        return Reply(realize(joint, ink, (joint.start,)), (), ink, (), "demo")

    def supply(q, consult, **kw):
        assert not consult
        return render(q.seen.folio)

    maker = SimpleNamespace(agent=agent, native=True, joint=joint, render=render, answer=supply)
    return ConsultationWriter(SimpleNamespace(agent=agent, consult=ask), maker), log


def test_no_repair_when_wrong_record_or_miss(joint, tmp_path):
    # A mismatched title deliberately returns the wrong document here.
    model, log = simulation(joint, "文")
    q = model.agent.see("Read 時計")
    q.seen.view.text = "metadata"
    value = model.answer(q)
    assert log == ["Read 時計"] and value.title == "文"
    assert value.reply.visual.cells[0].digest == value.evidence["slots"][0]["archived"]
    assert value.evidence["status"] == "identical"
    assert value.evidence["outputs"][0]["input"] == [value.evidence["slots"][0]["index"]]
    miss, _ = simulation(joint, "足")
    lost = miss("card")
    assert lost.reply is None and lost.document is None
    status = save(miss, lost, tmp_path / "test")
    assert status["status"] == "miss" and not (tmp_path / "test/answer.eqg").exists()


def test_supplied_ink_survives_metadata_and_is_compared(joint, tmp_path):
    model, log = simulation(joint, "文")
    lib = model.agent.model.shelf
    s = display(joint, lib, lib.page)
    other = Glyph.from_image(Image.new("RGBA", (11, 9), (0, 8, 15, 52)), text="文", suggested="字")
    cells = list(s.surface.cells)
    at = next(k for k, v in enumerate(cells) if v.digest == s.originals.cells[0].digest)
    cells[at] = other
    answer = model(Folio(tuple(cells)), question="Photo")
    assert not log and answer.visit is None and answer.evidence["status"] == "changed"
    assert answer.reply.visual.cells[0].digest == other.digest
    assert answer.evidence["outputs"][0]["stages"] == []
    path = tmp_path / "saved"
    save(model, answer, path)
    used = joint.read(loads((path / "answer.eqg").read_bytes(), joint)).cells
    assert used.cells == (other.anonymous(),)
    no_text = model(Folio((replace(other, text=None),)))
    assert no_text.evidence["status"] == "unverified" and not log
    assert dumps(joint.encode(no_text.reply.visual)) == (path / "answer.eqg").read_bytes()
