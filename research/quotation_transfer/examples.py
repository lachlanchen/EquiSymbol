"""Reprint six public replies in their original order, off the measurement panels."""

from pathlib import Path
from tempfile import TemporaryDirectory

from equisymbol import short_answer
from . import emit as m
from .train import HERE, OUT, WEIGHTS, c, press, start


def proof():
    tick = start()
    prior = c.BASE / "visible-answer/examples/replay.json"
    reference = c.read(
        prior, "0f54e9ae1f196f70d504ee78ddd2f48beff9343458425b2d6255c8e3af8bc213"
    )
    closed = c.read(
        OUT / "deployment.json",
        "9eeba478113a1b218edc58c4864ca1fc700adff1fd2bdb8a561e2ef79a76f2d6",
    )
    c.verify(closed["bindings"])
    release = c.read(
        OUT / "freeze.json",
        "8999e14791002f967bef1ec80cf6b6d8facda5bfcd9450e6ee4ac8122e8e1ade",
    )
    fit = c.read(OUT / "fit.json", release["fit"])
    views = ("original", "mono", "slanted", "mixed")
    assert release["appearance"] == press.provenance(False)
    dest = OUT / "illustrations"
    if dest.exists():
        raise FileExistsError(dest)
    nets = {"original": m.ink.Reader.load(expected=fit["control"])}
    for n, p in fit["states"].items():
        nets[n] = m.ink.Reader.load(WEIGHTS / n, expected=p)
    library = c.pins(
        [
            prior,
            OUT / "deployment.json",
            OUT / "freeze.json",
            OUT / "fit.json",
            HERE / "examples.py",
            HERE / "press.py",
            HERE / "emit.py",
            Path("equisymbol/short_answer.py"),
            Path("equisymbol/answer_ink.py"),
        ]
    )
    typesetter = press.Press(views)
    trials = []
    with TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp) / "illustrations"
        root.mkdir()

        def keep(stream):
            n = len(stream.ink)
            page = stream.ink.canvas(columns=min(32, n))
            png = root / "canvas.png"
            page.save(png)
            h = c.sha(png)
            png.replace(root / (h + ".png"))
            return dict(
                png=h,
                length=n,
                packet=c.digest(stream.payload),
                pixels=stream.ink.fingerprint,
            )

        assert len(reference["cases"]) == 6
        for j, x in enumerate(reference["cases"]):
            c.verify(x["original"])
            expected = x["choice"]
            assert (
                str(j // 3 + 1) == x["example"]
                and x["input"] == ("typed", "altered-photo", "altered-choice")[j % 3]
            )
            path = next(Path(p) for p in x["original"] if p.endswith("answer.eqg"))
            source = m.Carrier.receive(m.lexicon(), path.read_bytes())
            assert (
                source.ink.fingerprint == expected["source"] and not source.unidentified
            )
            record = {}
            for view in views:
                row = m.Carrier.make(m.lexicon(), m.draw(typesetter, view, source))
                out = {}
                for arm, net in nets.items():
                    item, cut = short_answer.quote(net, row)
                    if view == arm == "original":
                        assert all(expected[k] == item[k] for k in ("start", "stop"))
                        assert cut.ink.fingerprint == expected["output"]
                    assert row.ink.cells[item["start"] : item["stop"]] == cut.ink.cells
                    out[arm] = dict(**item, **keep(cut))
                record[view] = dict(**keep(row), outputs=out)
            trials.append(dict(example=x["example"], input=x["input"], views=record))
        c.verify(library)
        digest = c.save(
            root / "record.json",
            dict(cases=trials, bindings=library, cost=c.cost(tick)),
        )
        root.rename(dest)
    print(digest)


if __name__ == "__main__":
    proof()
