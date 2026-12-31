"""Archive the installation check without redistributing the underlying prompts."""

import sys
from pathlib import Path
from subprocess import check_output
from . import study as s
from .study import c


def main(verified, browser, name, checkout):
    assert name.isalnum() and len(checkout) == 40
    dest = s.W / name
    t, b = s.begin(
        "application",
        s.R / "application.py",
        s.R / "browser.py",
        "research/visual_desk/browser.py",
        "research/visual_desk/held.py",
        "tools/ilm-glyphs",
        *(
            s.E / "day" / p
            for p in [
                "workbook_models.py",
                "workbook.py",
                "unified_answers.py",
                "static/lens.js",
                "static/lens.html",
                "static/lens.css",
            ]
        ),
        "equisymbol/glyphs.py",
    )
    assert all(
        c.digest(check_output(["git", "show", checkout + ":" + k])) == v
        for k, v in b.items()
        if not Path(k).is_absolute()
    )
    decision = s.read("verification", verified)
    assert decision["verified"] and decision["optional"]
    doc = c.read(dest / "result.json", browser)
    assert doc["initial"] == verified and doc["verified"]
    assert doc["source"] == c.sha(s.R / "browser.py") and doc["browser"] == c.sha(
        Path("research/visual_desk/browser.py")
    )
    assert (
        doc["reader"]["memory.swap.max"] == 0 and doc["client"]["memory.swap.max"] == 0
    )
    result = s.read("result", decision["result"])
    model = s.read("fit", result["fit"])
    sha = model["files"]["reader.json"]
    s.file(model, "reader.json")
    assert set(doc["rows"]) == {"desktop", "phone"}
    for label, rows in doc["rows"].items():
        assert len(rows) == 8 and len({x["tag"] for x in rows}) == 8
        for r in rows:
            assert r["matched"] and not r["missing"] and r["seconds"] > 0
            tag = r["tag"]
            folder = dest / label / tag
            assert c.sha(dest / label / (tag + ".png")) == r["display"]
            assert not r.get("error")
            if r["action"] != "declined":
                assert c.sha(folder / "answer.eqg") == r["output"]
            else:
                assert r["output"] is None and not (folder / "answer.eqg").exists()
    for x, y in zip(doc["rows"]["desktop"], doc["rows"]["phone"], strict=True):
        assert all(x[k] == y[k] for k in ("tag", "action", "output", "expected"))
    q = [r for cases in doc["rows"].values() for r in cases]
    s.finish(
        "application",
        t,
        b,
        verified=True,
        checkout=checkout,
        index=sha,
        control=verified,
        replay=browser,
        attempts=len(q),
        matched=sum(v["matched"] for v in q),
        drift=max(v["score_difference"] for v in q),
        screens=doc["rows"],
        memory={k: doc[k]["memory.peak"] for k in ("reader", "client")},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
