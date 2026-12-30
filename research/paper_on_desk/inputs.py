"""Original printed documents and public questions only. Page projections are withheld."""

from . import study as s
from .study import c
from research.scientific_reading import study as sc

RESERVE = "52ff1e6226300ae4f7f60e457165df63f9ae941fadb5fb3faaa0501fda6017e8"
PROMPTS = "0bbf5f664b2a86931b450998d09168ac08ee5689a04c416c6cc8bb4bcdf570c2"


def prompt_file():
    return c.check(sc.W / "dev.jsonl.gz", PROMPTS)


def records(acquisition):
    release = s.read("downloads", acquisition)
    assert release["bindings"][str(s.path("reserve"))] == RESERVE
    selected = s.read("reserve", RESERVE)["cases"]
    prompts = {r["id"]: r["questions"] for r in c.consume(prompt_file(), PROMPTS)}
    assert len(prompts) == 281 and len(selected) == 48
    for row, rec in zip(selected, release["calls"], strict=True):
        assert rec["id"] == row["id"] == c.digest(row["arxiv"])
        if row["split"] == "train":
            continue
        assert row["split"] == "dev"
        requests = prompts[row["id"]]
        assert [r["key"] for r in requests] == row["questions"]
        assert all(set(r) == {"key", "body", "at"} for r in requests)
        path = None
        if rec["file"]:
            assert rec["file"] == row["arxiv"] + ".pdf"
            path = s.file(release, rec["file"])
        yield row, path, requests


def partner(i, qs):
    from research.scientific_reading.papers import clean

    key = clean(qs[i]["body"])
    for delta in range(1, len(qs)):
        j = (i + delta) % len(qs)
        if clean(qs[j]["body"]) != key:
            return j
    return None
