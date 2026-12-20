"""Inspect isolated changes from the released drawing-only decisions."""

from collections import Counter
from .grade import c, d, src, TRIALS, RESULT


def audit():
    pin = "c4947f46b4e0439a4293fb066a2185e9d6afadfd8d4d3250468d78eda41d3099"
    results = c.read(RESULT, pin)
    tested = list(c.consume(TRIALS, results["private"]))
    frozen = c.read(d.E / "freeze.json", results["freeze"])
    pages = list(c.consume(src.H / src.CAMERA, frozen["files"][src.CAMERA]))
    assert len(tested) == len(pages) == 128
    summary = {}
    for flag, key in ((False, "current"), (True, "repeat")):
        gains = Counter()
        losses = Counter()
        missing = Counter()
        n = 0
        for item, original in zip(tested, pages, strict=True):
            assert (item["prior"], item["page"]) == (
                original["prior"],
                original["page"],
            )
            if item["prior"] != flag:
                continue
            for f in original["camera"]["items"]:
                if f["reading"] is None:
                    missing["total"] += 1
                    if f["letters"]:
                        missing["letters_detected"] += 1
            for q in item["queries"]:
                if q["unit"] != "drawing":
                    continue
                n += 1
                a, b = (q["arms"][t]["exact"] for t in ["paired", "compact"])
                if a == b:
                    continue
                assert q["scope"] == "named"
                (gains if a else losses)[
                    f"{q['language']} {q['predicted_location']} {'+'.join(q['predicted_units'])}"
                ] += 1
        delta = results[key]["drawing"]
        assert delta["compact"]["n"] == n
        assert (
            gains.total() - losses.total()
            == delta["paired"]["exact"] - delta["compact"]["exact"]
        )
        summary[key] = dict(n=n, gains=gains, losses=losses, unread=missing)
    print(summary)
    c.save(
        d.E / "retention.json",
        dict(result=pin, bindings=c.pins([d.R / "retention.py"]), panels=summary),
    )


if __name__ == "__main__":
    audit()
