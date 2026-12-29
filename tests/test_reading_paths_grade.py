"""One physical call per source and independent spelling plus address checks."""

from copy import deepcopy
import numpy as np
import pytest

from research.reading_paths import check, score, study, write


def test_addresses_bootstrap_joint():
    frames = []
    rng = np.random.default_rng(111)
    books = {}
    for j, k in enumerate(study.ALL):
        books[k] = (j * 10, j * 10 + 10)
        for i in range(8):
            frames.append(dict(edition=k, page=i + 1, ordinal=len(frames)))
    data = {"within": rng.random((528, 10, 10)), "global": rng.random((528, 10, 90))}
    data["within"][456, :, 1] = 5
    data["within"][457, 0, 0] = data["within"][457, 0, 1] = 5
    indexes = list(write.addresses(frames, data, books))
    assert indexes[0]["specified"] == 0 and indexes[0]["other"] == 1
    assert indexes[7]["other"] == 0 and indexes[8]["other"] == 11
    assert indexes[0]["chain"] == 1 and indexes[1]["chain"] == 0
    answers = []
    for i, row in enumerate(indexes):
        answers.append(
            {
                k: dict(
                    address=v,
                    answer=dict(
                        text="42", stop="cap" if i == 4 else "stop", valid=True
                    ),
                )
                for k, v in row.items()
            }
        )
    rows = [
        score.record(
            456 + i,
            "within",
            dict(**frame, answers=["42"]),
            books,
            data["within"][456 + i],
            answers,
        )
        for i, frame in enumerate(frames)
    ]
    assert rows[0]["reading"]["chain"]["joint"] is False
    assert rows[0]["reading"]["chain"]["answer"] is True
    assert rows[1]["methods"]["chain"]["tied"]
    assert rows[4]["reading"]["specified"]["answer"] is False
    record = score.measure(rows)
    assert record["reading"]["other"]["joint"] == 0
    assert record["reading"]["specified"]["joint"] == 71
    assert check.group(record, rows) > 0
    wrong = deepcopy(record)
    wrong["rank"]["chain-bigram"]["delta"] += 0.1
    with pytest.raises(AssertionError):
        check.group(wrong, rows)


def test_new_sources_no_access():
    # Test only against fictional arrays and hard ties.
    table = np.array([[1.0, 2.0, 2.0, -np.inf]] * 10)
    row = score.record(0, "web", dict(edition="photo", page=3), None, table, None)
    assert row["methods"]["chain"]["rank"] == 2 and row["methods"]["chain"]["tied"]
    check.verify_case(row, table, 4, 0)
    row["target"] = 0
    with pytest.raises(AssertionError):
        check.verify_case(row, table, 4, 0)
