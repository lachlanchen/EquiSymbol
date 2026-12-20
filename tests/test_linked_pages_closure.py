from research.linked_pages import free, closure, project, sources


def rows():
    data = []
    for section in ("pair", "single"):
        for language in ("en", "zh"):
            for j in range(14):
                data.append(
                    sources.make(
                        "test",
                        language,
                        f"{section}/{j}",
                        [{}] * (1 if section == "single" else 2),
                        section,
                    )
                )
    for i, x in enumerate(data):
        x["index"] = i
    return [
        dict(
            **v,
            n=1500 - v["index"],
            message={"chunks": [], "ink": v["id"], "planes": []},
        )
        for v in project.presentations(data)
    ]


def test_full_roster_and_batch_budget():
    data = rows()
    parts = list(closure.requests(free.TEST, data))
    assert set.union(*[{p["id"] for p in group} for group in parts]) == {
        p["id"] for p in data
    }
    assert sum(map(len, parts)) == 140
    assert all(q["limit"] == 128 for group in parts for q in group)
    assert all(
        len(group) * max(p["prompt"]["n"] for p in group) <= 12288 for group in parts
    )
    for group in parts:
        assert len({(r["section"], r["language"]) for r in group}) == 1


def test_previous_files_are_not_new_conditions():
    assert set(free.EXPERIMENTS) == {
        ("order", "predict"),
        *((t, a) for t in ("order", "pages", "everyday") for a in ("regular", "fork")),
    }
    assert free.paths("order", "predict")[0].parent.name == "order"
    assert free.paths("pages", "regular")[0].parts[-4] == "linked-pages"
