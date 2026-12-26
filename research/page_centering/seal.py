"""Read every path, certificate, rank and emitted physical mark before references."""

from collections import Counter
from zipfile import ZipFile
import sys

from research.ink_prediction import emit
from research.visual_dialogue import common as c, prepare, responses
from research.question_contrast.project import processor
from . import study as s, write


def replay(info):
    search = s.read("rank", info["rank"])
    results = write.ranks(search)
    replies = info["replies"]
    folder = write.DIRECTORY
    with prepare.Planes("panel", s.old.REPLAY) as a:
        data = write.Search(search, a, processor().tokenizer)
    batch = write.batches(data)
    emit.validate(replies, batch, 0, info["rank"])
    paths = replies["files"]
    seen = set()
    out = {}
    source = iter(c.consume(folder / emit.ITEMS, paths[emit.ITEMS]))
    with ZipFile(c.check(folder / emit.PACKETS, paths[emit.PACKETS])) as archive:
        for j, group in enumerate(batch):
            for call in group:
                rec = next(source)
                entry = data.turns[call.i]
                assert emit.address(entry, call, j) == {
                    k: v
                    for k, v in rec.items()
                    if k not in ("record", "marks", "packet")
                }
                responses.replay(archive, rec, seen)
                key = entry["pair"], entry["slot"]
                assert key not in out
                out[key] = (entry, rec)
        assert (
            next(source, None) is None and len(out) == 640 and set(out) == set(results)
        )
        assert set(archive.namelist()) == {k + ".eqg" for k in seen}
        assert len(seen) == replies["assets"] == len(archive.infolist())
    return results, out


def main(pin):
    t = s.begin("sealed")
    record = s.read("write", pin)
    bound = record["bindings"] | s.bind(s.path("write"), s.R / "seal.py")
    cases, answers = replay(record)
    s.publish(
        "sealed",
        t,
        bound,
        write=pin,
        rank=record["rank"],
        cases=len(cases),
        paths=len(cases) * 4,
        stops=dict(Counter(x[1]["record"]["stop"] for x in answers.values())),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
