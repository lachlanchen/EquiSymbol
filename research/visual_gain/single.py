"""Reproduce the interactive screen with standalone requests on the same 52 rows."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
from research.visual_dialogue import (
    common as c,
    device,
    prepare,
    responses as r,
    single,
)
from equisymbol.visual_dialogue import layout, surface, gated
from . import inputs as b, collect, roster as q

OLD = "d108e9ef19204f9456116b45fce80df7649c7033f520aaddd438c921666406c8"


def run(pin):
    start = c.start()
    frozen = collect.closure("visual", pin)
    calls, _ = collect.records("visual", "adaptive", frozen["arms"]["adaptive"])
    calls = {x["row"]: x for x in calls if x["view"] == "photograph"}
    previous = c.read(single.STUDY, OLD)
    assert previous["freeze"] == b.EARLIER and len(calls) == 1165
    files, cases, arms = b.bind(frozen["planes"])
    files.update(
        {
            str(single.STUDY): OLD,
            str(q.E / "visual-freeze.json"): pin,
            str(layout.WEIGHT): layout.CHECKSUM,
            **c.pins((c.M / "gated.py", q.R / "single.py", *single.CODE)),
        }
    )
    c.verify(files)
    trained = collect.checked_fit(frozen["fit"], frozen["planes"])
    indexes = list(single.chosen(cases))
    assert len(indexes) == 52 and indexes == previous["rows"]
    saved = []
    gpu = {}
    dest = q.W / "single"
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=q.W) as tmp, ZipFile(
        c.frames(q.PANEL)
    ) as sources, prepare.Planes("panel", b.PANEL) as cache:
        path = Path(tmp) / "rows"
        path.mkdir()
        seen = set()
        with device.open_reader(gpu) as trunk, ZipFile(path / "pictures.zip", "w") as z:
            proc = device.pp.processor()
            update = collect.session(trunk, arms, "adaptive", trained)
            model = gated.Reader(
                proc, trunk, layout.detector(trunk.device, layout.WEIGHT), delta=update
            )
            surface.partner()
            for i in indexes:
                old = calls[i]
                page = sources.read(old["page"] + ".png")
                ask = sources.read(old["question"] + ".png")
                target = cache.prompt(cache.turns[i]["variants"]["photograph"])
                begin = device.tick()
                with model.stream(page) as request:
                    view, physical, past = request.request(ask)
                    ready = device.tick()
                    assert (
                        past is None
                        and request.head is None
                        and request.source.hash == old["page"]
                        and view.hash == old["question"]
                    )
                    assert (
                        view.positions is not None
                        and request.source.positions is not None
                    )
                    single.compare(physical, target)
                    wall = device.tick()
                    result = request.write(view, limit=old["limit"])
                    end = device.tick()
                    decision = model.decision()
                assert not result.reused and result.prompt_positions == old["n"] == len(
                    target.ids
                )
                new = c.orjson.loads(c.orjson.dumps(r.archive(z, seen, result.answer)))
                saved.append(
                    dict(
                        **{
                            k: old[k]
                            for k in (
                                "id",
                                "n",
                                "row",
                                "page",
                                "question",
                                "limit",
                                "task",
                                "group",
                                "input",
                            )
                        },
                        **new,
                        equal=single.change(old, new),
                        prepare_s=ready - begin,
                        write_s=end - wall,
                        decision=decision,
                        original_active=old["active"],
                        difference=decision["prediction"] - old["score"],
                    )
                )
        ledger = c.rows(path / "records.jsonl.gz", saved)
        assert saved == list(c.consume(path / "records.jsonl.gz", ledger))
        with ZipFile(path / "pictures.zip") as z:
            single.check_rows(saved, calls, z, indexes)
        assert gpu["base"] == previous["gpu"]["base"]
        c.verify(files)
        record = dict(
            bindings=files,
            freeze=pin,
            total=single.measure(saved),
            rows=indexes,
            by_task={
                t: single.measure([x for x in saved if x["task"] == t])
                for t in sorted(set(x["task"] for x in saved))
            },
            active=sum(x["decision"]["update_applied"] for x in saved),
            changed_decisions=sum(
                x["decision"]["update_applied"] != x["original_active"] for x in saved
            ),
            max_score_drift=max(abs(x["difference"]) for x in saved),
            files={p.name: c.sha(p) for p in path.iterdir()},
            gpu=gpu,
            cost=c.cost(start),
        )
        path.rename(dest)
    print(
        "single", c.save(q.E / "single.json", record), record["total"], record["cost"]
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
