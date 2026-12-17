"""The separately signed grader selects one answer list per original question."""

from hashlib import sha256
from pathlib import Path


def test_only_index_changed():
    signed = Path(__file__).with_name("grade.py").read_bytes()
    scorer = Path(__file__).with_name("questions.py").read_bytes()
    assert (
        sha256(signed).hexdigest() == "2717846b1b55ea2ed3b7230a2da08227b253c59015e89e2eeaaff9d1bb03aeba"
    )
    before = b"texts[j], j, passage, truth, visible"
    assert signed.count(before) == 1
    assert scorer == signed.replace(before, b"texts[j], j, passage, truth[j], visible")


def test_two_questions_use_distinct_alternatives(monkeypatch):
    from . import questions as run

    key = next(k for k in run.r.NAMES if k[:2] == "en")
    record = dict(key=key, id="fixture", passage="One two one.", questions=["First?", "Second?"])
    truth = [[[0, 3], [8, 11]], [[4, 7]]]
    targets = dict(id="fixture", key=key, targets=truth)
    pictures = dict(id="fixture", sizes={})
    fonts = {}
    cases = []
    pages = {}
    for face in run.r.VIEWS:
        fonts["en", face] = printer = run.r.printer(key, face)
        image, _ = printer.print(record["passage"])
        pictures["sizes"][face] = list(image.size)
        pictures[face] = face
        pages[face] = run.r.old.encode(image, "clean")
        for j in [0, 1]:
            cases.append(
                dict(slot=j, condition="aligned", format=face, reply={}, camera="reader", timing=[])
            )

    def checked(out, inputs, image, query, slot, passage, spans, visible, payload):
        assert spans == truth[slot]
        return dict(slot=slot, words=[passage[a:b] for a, b in spans])

    monkeypatch.setattr(run.replay, "other_scores", lambda *args: {})
    monkeypatch.setattr(run.replay, "local_score", checked)
    result = run.score_article(
        record, targets, pictures, [], cases, fonts, lambda category, key: pages[key]
    )
    for face in run.r.VIEWS:
        first, second = result["scores"]["reader-" + face]
        assert first["words"] == ["One", "one"]
        assert second["words"] == ["two"]
