"""Ask the unchanged visual writer on the automatically selected page."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from equisymbol.visual_dialogue import prompt, surface
from research.ink_prediction import emit, fit, learner
from research.question_contrast.project import processor
from research.reading_field import study as device
from research.visual_dialogue import common as c, prepare
from research.page_search import write as prior
from . import study as s
from . import rank

MODE = prior.MODE
DIRECTORY = s.WRITING
INK = prior.INK
batches = prior.batches


def ranks(record):
    assert record["baseline"] == s.PANEL and tuple(record["modes"]) == rank.MODES
    baseline = rank.records()
    groups = rank.pages(baseline)
    out = {}
    for r in c.consume(s.RANK, record["ledger"]):
        key = r["pair"], r["slot"]
        assert key not in out and key in baseline
        b = baseline[key]
        assert b["library"] == r["library"] and b["index"] == r["index"]
        assert b["adjusted"]["winner"] == r["previous"]
        assert set(r["votes"]) == set(rank.MODES)
        for mode, value in r["votes"].items():
            scores = value["scores"]
            assert len(scores) == len(groups[r["library"]])
            visual = b["adjusted"]["scores"]
            assert value["winner"] == max(
                range(len(scores)),
                key=lambda i: (scores[i], visual[i] if mode != "note" else 0),
            )
        out[key] = r
    assert set(out) == set(baseline) and len(out) == record["cases"] == 640
    return out


def indexed(record):
    previous = s.base.read("rank", s.centered.PANEL)
    rows = ranks(record)
    original = list(prior.indexed(previous))
    pages = [r for r, k, _ in original if k["slot"] == 0]
    for entry, ref, _ in original:
        r = rows[ref["pair"], ref["slot"]]
        target = pages[r["pair"] - r["index"] + r["votes"]["hybrid"]["winner"]]
        assert entry["library"] == r["library"] == target["library"]
        yield entry, r, target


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


def main(pin):
    start = s.begin("write", True)
    assert not DIRECTORY.exists()
    record = s.read("rank", pin)
    old = s.old.read("fit-ink", INK)
    bound = record["bindings"] | s.bind(
        s.path("rank"),
        s.R / "write.py",
        s.base.R / "write.py",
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
