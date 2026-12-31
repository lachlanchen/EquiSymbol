from equisymbol import number_places as m
from research.paragraph_arithmetic import course


def test_own_addresses_across_overlapping_windows():
    length, q = 4096, 63
    plan = course.net.windows(length, q)
    assert len(plan) >= 5
    positions = [0, plan[0].stop - 1, plan[0].stop, length - 8]
    points = [m.Place(i, i + 5, 12000000) for i in positions]
    sites = course.address(length, q, points)
    assert [i[0] for i in sites] == [0, 0, 1, len(plan) - 1]
    for (k, i, j), p in zip(sites, points, strict=True):
        assert plan[k].origin + i - q == p.start
        assert plan[k].origin + j - q + 1 == p.stop


def test_quote_matches_whole_words():
    page = "The record is record-breaking, and records last."
    assert course.locate(page, "RECORD") == [(4, 10), (14, 20)]
    assert course.locate(page, "a RECORD") == [(4, 10), (14, 20)]
    assert course.locate(page, "cord") == []
    assert not course.locate("A" * 100, "A" * 100)


def test_numerical_support():
    places = list(m.scan("in 2002 with 17.5 to 85"))
    assert course.numerical(places, m.reference("82.5")) == ["complement"]
    assert course.numerical(places, m.reference("67.5")) == ["difference"]
    assert course.numerical(places, m.reference("102.5")) == ["sum"]
    assert not course.numerical(places, course.LABEL)
    assert course.numerical(places, 0) == ["literal"]


def test_dev_kept_without_dereferencing_labels(monkeypatch):
    doc = {
        "title": {
            "passage": "A 4,861 word source." * 300,
            "qa_pairs": [
                {"query_id": "demo", "question": "Unknown?"},
                {"query_id": "second", "question": "A" * 400},
            ],
        }
    }
    monkeypatch.setattr(course, "corpus", lambda split: doc)
    rows, counts, stat = course.rows("dev")
    assert [x[1] for x in counts] == [course.LABEL] * 2
    assert len(rows) == 2 and rows[1]["sites"] == []
    assert len(rows[1]["question"]) == 256
    assert len(rows[0]["passage"]) == 4096
    assert stat["inventory"]["shortened_page"] == 1
    assert stat["inventory"]["excess_places"] == 1
