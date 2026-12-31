"""No release inputs. One composed question and two support entries."""

from collections import Counter
from copy import deepcopy

import pytest

from research.carried_answer import acquire, select


def original():
    return dict(
        _id="n",
        type="compositional",
        question="Where did the founder of the workshop settle?",
        answer="Lunan",
        evidences=[["Workshop", "founder", "Watson"], ["Watson", "residence", "Lunan"]],
        supporting_facts=[["Workshop", 0], ["Watson (designer)", 1]],
        context=[
            ["Workshop", ["Watson started work independently."]],
            ["Watson (designer)", ["He travelled. ", "He moved to Lunan."]],
        ],
    )


def example(key):
    x = select.extract(original(), Counter())
    x.update(
        id=str(key),
        first="a page " + key,
        second="a book " + key,
        titles=[key + " cap", key + " land"],
        entity=key + "son",
        final=key + "ton",
        whole="What is " + key + "?",
    )
    return x


def test_one_composed_question():
    r = original()
    got = select.extract(r, Counter())
    assert got["second"] == "He travelled. He moved to Lunan."
    assert got["entity"] == "Watson" and got["whole"] == r["question"]
    assert got["entity"] not in got["second"]
    assert got["titles"][1] not in got["second"]


def test_no_answer_in_prompt_or_first():
    original_row = original()
    for bad in (
        "answer",
        "first",
        "unlinked",
        "wrong_article",
        "ambiguous",
        "bad_index",
        "endpoint",
    ):
        raw = deepcopy(original_row)
        if bad == "answer":
            raw["question"] += " How far from Wat-son?"
        if bad == "first":
            raw["context"][0][1].append("He visited Lunan.")
        if bad == "unlinked":
            raw["evidences"][0][2] = "Campbell"
        if bad == "wrong_article":
            raw["supporting_facts"][1][0] = "Watsonia"
        if bad == "ambiguous":
            raw["context"].append(raw["context"][0])
        if bad == "bad_index":
            raw["supporting_facts"][1][1] = 2
        if bad == "endpoint":
            raw["answer"] = "Wales"
        reason = Counter()
        assert select.extract(raw, reason) is None and sum(reason.values()) == 1


def test_same_predicate_matches_and_unique_works():
    a, b, c, d = [example(k) for k in "abcd"]

    def get(rows):
        return list(select.pairs(rows, "dev", 3))

    assert get([a, b, c, d]) == get([b, d, a, c]) and len(get([a, b, c, d])) == 2
    b["titles"] = a["titles"]
    assert len(get([a, b, c, d])) == 1
    d["relation"] = "occupation"
    assert not get([c, d])
    d["relation"] = c["relation"]
    c["second"] += d["final"]
    assert not get([c, d])


def test_wrong_digest_or_extra_bytes_fail(tmp_path):
    import hashlib

    p = tmp_path / "data"
    p.write_bytes(b"abc")
    h = hashlib.sha256(b"abc").hexdigest()
    assert acquire.verify(p, 3, h) == p
    with pytest.raises(ValueError):
        acquire.verify(p, 4, h)
    with pytest.raises(ValueError):
        acquire.verify(p, 3, "0" * 64)
