from collections import Counter
from research.parallel_stories import reserve as r


def row(mov, plot, *stories):
    return dict(
        id=mov,
        title=mov,
        plot=plot,
        qa=[
            dict(id=f"item{i}", question=q, answers=["answer"], no_answer=False)
            for i, q in enumerate(stories)
        ],
    )


def test_shared_movie_and_question_and_no_unanswerable():
    x = row("m", "Testing", "Where?", "When?", "When?", "First?", "Why?")
    y = row("m", "Restated", " Why? ", "When?", "Second?", "Where?")
    y["qa"][3]["no_answer"] = True
    counts = Counter()
    (rec,) = r.extract([x], [y], counts)
    assert len(rec["questions"]) == 1 and rec["questions"][0]["question"] == "Why?"
    assert counts["ambiguous"] == counts["unanswerable"] == 1


def test_local_exposure_filters_either_account(monkeypatch):
    text = "".join(str(i % 10) for i in range(47))
    a = [row("x", "first", "q0"), row("y", "second", "q1"), row("z", "third", "q2")]
    b = [
        row("x", text + "film", "q0"),
        row("y", "other", "q1"),
        row("z", "elsewhere", "q2"),
    ]
    count = Counter()
    pool = list(r.extract(a, b, count))
    monkeypatch.setattr(r, "texts", lambda _: iter([("  ".join(text) + "end", ["Q1"])]))
    log = {}
    denied, banned = r.screen(pool, log)
    kept = list(r.pick(pool, denied, banned, count))
    assert len(kept) == 1 and kept[0]["movie"] == "z"
    assert denied == {"x"} and banned == {"q1"}
    assert not list(r.substrings(text[1:]))
