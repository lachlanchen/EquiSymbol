"""Recover original shareable PNGs from the sealed application downloads.

Only project-authored examples are admitted. No book rendering or test corpus
passage can enter the article through this route.
"""

from pathlib import Path
import sys
from equisymbol.visual_dialogue import exchange
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import common as c, interact


def main(pin):
    report = c.read(c.E / "desk/predict.json", pin)
    folder = c.W / "desk/predict"
    public = c.E / "desk/print"
    rows = report["rows"]
    selected = [next(r for r in rows if r["key"] == f"train-{v}-0") for v in (0, 1)]
    selected.append(next(r for r in rows if not r["exact"]))
    assert [r["key"] for r in selected] == ["train-0-0", "train-1-0", "parcel-0-1"]
    keep = {}
    for r in selected:
        name = r["key"]
        src = folder / (name + ".zip")
        doc, files = interact.unpack(c.check(src, r["file"]).read_bytes())
        vector = Carrier.receive(lexicon(), files["answer.eqg"])
        assert (
            not vector.corrections
            and vector.ink.fingerprint == doc["answer"]["visible"]
        )
        assert files["answer.png"] == exchange.preview(vector.ink)
        assert all(r[k] == doc["answer"][k] for k in ("text", "stop"))
        assert doc["model"]["adapter"] == report["model"]["adapter"]
        kept = {}
        for kind, path in (
            ("page", "page/image.png"),
            ("question", "question/image.png"),
            ("reply", "answer.png"),
        ):
            raw = files[path]
            if kind != "reply":
                assert interact.image(raw) == r[kind] == doc[kind]["image"]
            out = public / f"{name}-{kind}.png"
            digest = c.digest(raw)
            if out.exists():
                c.check(out, digest)
            else:
                c.install(out, lambda fd: fd.write(raw))
            kept[kind] = digest
        keep[name] = dict(
            archive=r["file"],
            answer=r["text"],
            expected=r["expected"],
            exact=r["exact"],
            fingerprint=vector.ink.fingerprint,
            files=kept,
        )
    assert (
        keep["train-0-0"]["files"]["question"] == keep["train-1-0"]["files"]["question"]
    )
    print(
        c.save(
            public / "sources.json",
            dict(desk=pin, extractor=c.sha(Path(__file__)), cases=keep),
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
