"""Preserve the two first directed differences and the exact selected ink."""

import json
import sys
from . import grade, study as s, pictures, panel
from .study import c
from .reports import ROOT


def main(pin):
    t, b = s.begin(
        "examples",
        s.path("verification"),
        s.path("result"),
        s.ROOT / "examples.py",
        s.path("pictures"),
    )
    v = s.read("verification", pin)
    assert v["verified"]
    d = s.read("result", v["result"])
    block = s.read("seal", d["seal"])
    coll = s.read("pictures", block["pictures"])
    rows = list(s.entries(d, grade.REPORTS))
    calls = {(e["method"], e["id"]): e for e in s.entries(coll, pictures.LEDGER)}
    q = {x["id"]: x for x in pictures.requests()}
    sources = {x["id"]: x["url"] for x in panel.sources()}
    asset = {}
    selected = {}
    path = s.PUBLIC / "specimens"
    path.mkdir(exist_ok=True)

    def keep(name, data, h):
        assert c.digest(data) == h
        file = path / name
        if file.exists():
            c.check(file, h)
        else:
            c.install(file, lambda f: f.write(data))
        asset[name] = h

    for tag, right in (("gain", True), ("loss", False)):
        case = next(
            (
                r
                for r in rows
                if r["answers"]["Across"]["hit"] == right
                and r["answers"]["Inside"]["hit"] != right
            ),
            None,
        )
        assert d["effects"]["Inside_hit"]["first"][tag] == (case and case["id"])
        if case is None:
            continue
        uid = case["id"]
        query = q[uid]
        source = sources[query["report"]]
        key = query["ink"]
        keep(tag + "-question.png", (ROOT / (key + ".png")).read_bytes(), key)
        data = dict(id=uid, query=key, source=source, page=query["page"], results={})
        for method in ("Inside", "Across"):
            g = case["answers"][method]
            call = calls[method, uid]
            if g["issue"]:
                folder = pictures.FOLDER / call["folder"]
                meta = c.read(folder / "record.json", call["packet"])
                assert meta["strips"]["answer"]["png"] == g["ink"]
                for ext, k in (("png", "ink"), ("eqg", "output")):
                    keep(
                        f"{tag}-{method}.{ext}",
                        (folder / ("answer." + ext)).read_bytes(),
                        g[k],
                    )
            else:
                assert call["error"]
            data["results"][method] = {
                k: g[k]
                for k in (
                    "issue",
                    "known",
                    "hit",
                    "exact",
                    "located",
                    "ink",
                    "output",
                    "precision",
                    "recall",
                )
            }
        selected[tag] = data
    release = None
    if d["decision"]["offer"]:
        release = s.WORK / "release.json"
        cfg = coll["methods"]["Across"]["reader"]
        assert cfg["state"] == coll["methods"]["Across"]["release"]
        c.check(s.WORK / s.model("Across"), cfg["state"])
        payload = (
            json.dumps(
                dict(format="EquiSymbol/Article/1", reader=cfg, verification=pin),
                sort_keys=True,
            )
            + "\n"
        ).encode()
        if not release.exists():
            c.install(release, lambda f: f.write(payload))
        release = c.sha(c.check(release, c.digest(payload)))
    s.finish(
        "examples",
        t,
        b,
        verification=pin,
        release=release,
        examples=selected,
        assets=asset,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
