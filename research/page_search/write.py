"""Ask the unchanged visual writer on the automatically selected page."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from equisymbol.visual_dialogue import prompt, surface
from research.ink_prediction import emit, fit, learner
from research.question_contrast.project import processor
from research.reading_field import study as device
from research.visual_dialogue import common as c, prepare, responses
from . import rank, study as s

INK = "50a78febd052017cf887d1a77949440996110cee3c16d6a888d16a6ea828b54e"
DIRECTORY = s.W / "answers"
MODE = "photograph"


def indexed(record):
    ft = s.read("fit", record["fit"])
    enc = s.read("features", ft["features"])
    data = s.read("data", enc["data"])
    rows = [
        r
        for r in c.consume(
            rank.features.project.SOURCE / "spec.jsonl.gz",
            data["files"]["spec.jsonl.gz"],
        )
        if r["split"] == "panel"
    ]
    assert [r["pair"] for r in rows] == list(range(320))
    groups = {k: [r for r in rows if r["library"] == k] for k in s.FAMILIES}
    for score in c.consume(rank.LEDGER, record["ledger"]):
        entry = rows[score["pair"]]
        shelf = groups[entry["library"]]
        assert shelf[score["index"]] == entry
        page = shelf[score["packed"]["winner"]]
        yield entry, score, page


class Search:
    def __init__(self, record, cache, tokenizer):
        self.prompt = cache.prompt
        self.turns = []
        for row, ranked, found in indexed(record):
            j = ranked["slot"]
            v = cache.turns[row["cases"][j]]
            f = cache.turns[found["cases"][0]]
            assert v["id"] == row["ids"][j] and f["id"] == found["ids"][0]
            a = f["variants"][MODE]["planes"][0]
            b = v["variants"][MODE]["planes"][1]
            assert (
                a["rgb"] == found["entry"]["rgb"] and b["rgb"] == row["asks"][j]["rgb"]
            )
            ids = prompt.script(
                tokenizer, prompt.roles("", True, True), [a["n"], b["n"]]
            )
            if row["pair"] == found["pair"] and row["same"]:
                assert tuple(v["variants"][MODE]["ids"]) == tuple(ids)
            shape = dict(ids=list(ids), planes=[a, b])
            self.turns.append(
                dict(
                    row=len(self.turns),
                    id=v["id"],
                    task=v["task"],
                    variants={MODE: shape},
                    pair=row["pair"],
                    found=found["pair"],
                    slot=j,
                    library=row["library"],
                    original=row["cases"][j],
                )
            )
        assert len(self.turns) == 640 and len(set(x["id"] for x in self.turns)) == 640


def batches(data):
    jobs = [
        responses.Call(
            t["row"], MODE, responses.LIMITS[t["task"]], len(t["variants"][MODE]["ids"])
        )
        for t in data.turns
    ]
    groups = []
    current = []
    for x in sorted(jobs, key=lambda item: (item.limit, item.n)):
        if current and (
            x.limit != current[0].limit
            or len(current) >= responses.SLOTS
            or x.n * (len(current) + 1) > responses.MAX_POSITIONS
        ):
            groups.append(tuple(current))
            current = []
        current.append(x)
    if current:
        groups.append(tuple(current))
    assert sum(map(len, groups)) == 640
    return groups


def main(pin):
    start = s.begin("write", True)
    assert not DIRECTORY.exists()
    record = s.read("rank", pin)
    old = s.old.read("fit-ink", INK)
    bound = record["bindings"] | s.bind(
        s.path("rank"),
        s.R / "write.py",
        s.old.path("fit-ink"),
        fit.trained("ink"),
        s.old.R / "emit.py",
        s.old.R / "learner.py",
        c.R / "responses.py",
        c.M / "ink_writer.py",
        c.M / "surface.py",
    )
    gpu = {}
    with prepare.Planes("panel", s.old.REPLAY) as cache:
        items = Search(record, cache, processor().tokenizer)
        groups = batches(items)
        with TemporaryDirectory(dir=s.W) as tmp:
            area = Path(tmp) / "writing"
            area.mkdir()
            with device.restore(s.old.FOLDER, gpu) as (net, proc):
                prepare.address(proc)
                learner.classifier(net)
                surface.partner()
                delta = emit.activate(net, "ink", old)
                output = emit.write(area, net, delta, items, groups, 0, pin)
            assert (
                output["cases"] == 640
                and emit.validate(output, groups, 0, pin) is not False
            )
            area.rename(DIRECTORY)
    s.publish("write", start, bound, rank=pin, ink=INK, replies=output, gpu=gpu)


if __name__ == "__main__":
    main(*sys.argv[1:])
