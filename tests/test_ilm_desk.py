"""A user-supplied collection must not change how the question is read."""

import json
import pytest
from equisymbol.desk import Desk
from radial.stream_ink_sheet import unpack
from radial.ilm.library import Entry

QUESTION = "Please show 山 with its pinyin and tone. Print a bronze inscription example, followed by a seal script example, and quote the entry for the origin in English."


def test_lookup_replay_on_new_documents(tmp_path):
    book = Desk({})
    stream = book.stream("山")
    missing = book.ask(QUESTION)
    assert missing.status == "absent" and missing.observed == stream.visual
    a = book.with_pages([("山", "one example")])
    b = book.with_pages({stream.visual: "a different page"})
    assert a.reader.pointer is b.reader.pointer is book.reader.pointer
    first = a.ask(QUESTION)
    second = b.ask(a.stream(QUESTION).blind())
    assert first.status == second.status == "located"
    assert first.query.visit.reference == second.query.visit.reference
    assert first.page == a.stream("one example").visual
    assert second.page == a.stream("a different page").visual
    assert first.answer is None and book.ask(QUESTION).page is None
    out = tmp_path / "entry"
    info = first.save(out)
    assert json.loads((out / "result.json").read_bytes()) == info
    assert unpack((out / "title.html").read_bytes()) == first.subject
    assert unpack((out / "page.html").read_bytes()) == first.page
    with pytest.raises(FileExistsError):
        second.save(out)
    with pytest.raises(ValueError):
        book.with_pages([("山", "A"), (stream, "B")])


def test_no_second_lookup_and_strict_actions():
    got = []

    def find(title):
        got.append(title)
        return Entry(title, "seen")

    desk = Desk(find)
    for value in [0, True, 129, 2.0, "1"]:
        with pytest.raises(ValueError):
            desk.ask(QUESTION, maximum=value)
    assert not got
    result = desk.ask(QUESTION, pictures_only=True)
    assert got == [result.subject] and result.page == result.subject
    assert result.subject == result.subject.strip_labels()
    assert result.bundle()[0]["answer"] is None
