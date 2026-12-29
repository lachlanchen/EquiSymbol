"""Reader inputs, including the original search result and exchanged question."""

import numpy as np
from . import study as s, passages as h

CASES = ("control", "predict", "other")
ALL = ("original", "overlap", *CASES)


class Collection:
    def __init__(self, record):
        self.meta = record
        self.images = np.load(s.file(record, "pages.npy"), allow_pickle=False)
        assert self.images.shape[1:] == (128,) and self.images.dtype == np.uint8
        self.keys = [b"", *map(bytes, self.images)]
        self.rows = list(s.records(record, "pages.gz"))
        assert len(self.rows) == record["rows"]
        self.panels = {}
        for name in s.PANELS:
            group = h.matches(self.rows, name)
            assert len(group) == record["panels"][name]["n"]
            for i, row in enumerate(group):
                assert i == row["i"] and row["original"] in row["windows"]
                assert row["q"] != group[row["donor"]]["q"]
                assert len(set(row["windows"])) == len(row["windows"])
            self.panels[name] = group

    def query(self, row, arm):
        return (
            self.panels[row["panel"]][row["donor"]]["q"] if arm == "other" else row["q"]
        )

    def ink(self, text):
        assert text and "\0" not in text
        return b"".join(self.keys[ord(k)] for k in text)

    def document(self, row):
        return [self.ink(p) for p in row["windows"]]

    def choice(self, row, receipt):
        items = row["windows"]
        score = h.overlap(row["q"])
        return dict(
            original=items.index(row["original"]),
            overlap=max(range(len(items)), key=lambda i: score(items[i])),
            **{a: receipt[a]["evidence"] for a in CASES},
        )


def load_cases(pin):
    selection = s.read("pickup", pin)
    data = Collection(s.read("reserve", selection["reserve"]))
    picks = list(s.records(selection, "picked.gz"))
    assert len(picks) == len(data.rows)
    for q, item in zip(data.rows, picks, strict=True):
        assert item["id"] == q["id"] and set(item) == {"id", *CASES}
    return selection, data, picks
