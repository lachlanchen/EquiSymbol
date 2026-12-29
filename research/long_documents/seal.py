"""Verify the input projections, source RGB, visible pixels and real stop events."""

from zipfile import ZipFile
import sys
from research.reading_glance import seal as visible
from research.reading_library import write as original
from equisymbol.document_eye import volume_store
from . import study as d, write
from .study import c

STAGE = "seal"
ROWS = "sealed.gz"


def replay(release):
    owner, plan, roster, docs, rows, keys = write.inputs(release["rank"])
    total = logical = steps = assets = 0
    verified = []
    for g, (entry, book) in enumerate(zip(roster, docs, strict=True)):
        directory, _ = volume_store.read(
            d.file(owner, book["name"]), book=entry["sha"], reader=owner["reader"]
        )
        images = directory.identities
        assert list(images) == book["images"] and len(images) == entry["count"]
        with ZipFile(d.file(release, write.name(g))) as bank:
            batch = write.read(bank, release["bindings"], release["rank"], g)
            names = {"records.json"}
            for q, card in zip(entry["questions"], batch["cards"], strict=True):
                i = q["row"]
                assert q["ink"] == rows[i]["query"] and card["row"] == i
                addresses = write.selection(q, entry, rows[i], keys[i])
                assert addresses == card["requested"]
                assert set(card["pixels"]) == {
                    images[n - 1] for n in addresses.values()
                }
                for rgb, answer in card["pixels"].items():
                    index = answer["page"]
                    record = answer["record"]
                    assert (
                        index in addresses.values()
                        and answer["source"]
                        == rgb
                        == images[index - 1]
                        == record["view"]
                    )
                    assert (
                        record["question"] == q["ink"]
                        and record["writer"] == "ink"
                        and record["budget"] == 2560
                    )
                    expected = {k: f"{i}/{index}/{k}" for k in original.CORE}
                    assert not names.intersection(expected.values())
                    names.update(expected.values())
                    step = visible.replay(
                        record, {k: bank.read(path) for k, path in expected.items()}
                    )
                    total += 1
                    steps += step
                    assets += len(expected)
                answers = {
                    k: dict(
                        page=n,
                        rgb=images[n - 1],
                        reply=card["pixels"][images[n - 1]]["record"]["answer"],
                    )
                    for k, n in addresses.items()
                }
                logical += len(answers)
                verified.append(
                    dict(row=i, group=g, ink=q["ink"], pages=len(images), arms=answers)
                )
            assert len(names) == len(bank.namelist()) and names == set(bank.namelist())
    assert (
        total == release["actual"]
        and logical == release["logical"]
        and len(verified) == plan["requests"]
    )
    return verified, dict(
        actual=total,
        logical=logical,
        steps=steps,
        assets=assets,
        requests=len(verified),
    )


def main(pin):
    t, bind = d.begin(STAGE, d.R / "seal.py", d.path("write"), *write.FILES)
    release = d.read("write", pin)
    verified, report = replay(release)
    files = {ROWS: c.rows(d.W / ROWS, verified)}
    assert d.rows(dict(files=files), ROWS) == verified
    d.publish(STAGE, t, bind, write=pin, rank=release["rank"], files=files, **report)


if __name__ == "__main__":
    main(*sys.argv[1:])
