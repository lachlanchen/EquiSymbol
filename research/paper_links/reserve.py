"""Reserve original documents on the next disjoint series of article addresses."""

import re
from research.printed_lines import study as old, sources as base
from research.paper_on_desk import sources, inputs
from research.scientific_reading import papers, study as origin
from . import study as s
from .study import c


def main():
    t, b = s.begin(
        "reserve",
        s.R / "reserve.py",
        sources.s.R / "sources.py",
        sources.s.R / "inputs.py",
        origin.R / "study.py",
        origin.R / "papers.py",
        c.check(origin.ARCHIVE, origin.SOURCE),
        inputs.prompt_file(),
        c.check(sources.s.path("reserve"), inputs.RESERVE),
        c.check(old.path("reserve"), base.RESERVE),
    )
    questions = {
        x["id"]: [q["key"] for q in x["questions"]]
        for x in c.consume(inputs.prompt_file(), inputs.PROMPTS)
    }
    first = sources.s.read("reserve", inputs.RESERVE)["cases"]
    first += old.read("reserve", base.RESERVE)["cases"]
    rank = sources.rank
    ids = sorted(papers.original("dev")[1], key=lambda k: (rank("dev", k), k))
    assert set(map(c.digest, ids)) == set(questions) and len(ids) == 281
    assert ids[:88] == [x["arxiv"] for x in first if x["split"] == "dev"]
    cases = []
    for n, k in enumerate(ids[88:144], 88):
        assert re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}", k)
        cases.append(
            dict(
                id=c.digest(k),
                ordinal=n,
                rank=rank("dev", k),
                arxiv=k,
                url="https://arxiv.org/pdf/" + k,
                split="dev",
                questions=questions[c.digest(k)],
            )
        )
    assert len({x["arxiv"] for x in first + cases}) == 148
    assert len({q for row in first + cases for q in row["questions"]}) == sum(
        len(row["questions"]) for row in first + cases
    )
    s.finish(
        "reserve",
        t,
        b,
        cases=cases,
        questions=sum(len(row["questions"]) for row in cases),
    )


if __name__ == "__main__":
    main()
