"""Four complete visual runs on the same original documents. No references."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from equisymbol.visual_dialogue import network, surface
from research.visual_dialogue import common as c, device, responses as r, fit as earlier
from . import emit, fit, forecast, scans

ARMS = ("untouched", "predict", *forecast.ARMS)
ROOT = fit.W / "scans"
FILES = ("answers.jsonl.gz", "packets.zip")
CODE = fit.R / "scan_output.py"


def bind(sources, small, future, predict):
    src = fit.load("scans/sources", sources)
    bindings, models = emit.paired(small, future)
    old = earlier.check_arm("predict", predict)
    assert old["gpu"]["base"] == models["small"]["gpu"]["base"]
    models["predict"] = old
    bindings.update(
        {
            **src["bindings"],
            str(fit.E / "scans/sources.json"): sources,
            str(c.E / "predict.json"): predict,
            **c.pins([CODE]),
        }
    )
    c.verify(bindings)
    return bindings, models


def prompt_address(cache, q, j):
    row = cache.turns[q.i]
    data = r.bind_row(row, row, q, j)
    data["original_index"] = row["index"]
    data["source_file"] = row["encoded"][int(q.key == "replacement")]
    return data


def run(arm, *pins):
    clock = c.start()
    if arm not in ARMS:
        raise ValueError("Unexpected model")
    dest = fit.fresh("scans/" + arm)
    if (ROOT / arm).exists():
        raise FileExistsError(ROOT / arm)
    bindings, models = bind(*pins)
    ROOT.mkdir(exist_ok=True, parents=True)
    gpu = {}
    rows = []
    seen = set()
    with scans.Scans(pins[0]) as cache, TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "out"
        folder.mkdir()
        groups = r.plan(cache.turns)
        with device.open_reader(gpu) as trunk, ZipFile(
            folder / FILES[1], "x"
        ) as archive:
            net = emit.activate(trunk, arm, models)
            init = device.tick()
            surface.partner()
            start = device.tick()
            network_time = 0.0
            for j, g in enumerate(groups):
                batch = [cache.prompt(cache.turns[q.i]["variants"][q.key]) for q in g]
                before = device.tick()
                replies = network.generate(trunk, batch, net, limit=g[0].limit)
                network_time += device.tick() - before
                for q, result in zip(g, replies, strict=True):
                    rows.append(
                        {
                            **prompt_address(cache, q, j),
                            **r.archive(archive, seen, result),
                        }
                    )
                if (j + 1) % 24 == 0 or j + 1 == len(groups):
                    print(
                        arm,
                        j + 1,
                        len(groups),
                        len(rows),
                        round(device.tick() - start, 3),
                        flush=True,
                    )
            elapsed = device.tick() - start
        assert gpu["base"] == models["predict"]["gpu"]["base"] and len(rows) == 768
        c.rows(folder / FILES[0], rows)
        c.verify(bindings)
        report = dict(
            bindings=bindings,
            arm=arm,
            inputs=pins[0],
            weights=models.get(arm, {}).get("weights"),
            gpu=gpu,
            cost=c.cost(clock),
            decisions=sum(len(row["record"]["feedback"]) for row in rows),
            codebook_s=start - init,
            production_s=elapsed,
            network_and_stream_s=network_time,
            files={name: c.sha(folder / name) for name in FILES},
            seen=len(seen),
            order=r.order(groups),
        )
        folder.rename(ROOT / arm)
    print("written", c.save(dest, report), flush=True)


def read(arm, pin):
    meta = fit.load("scans/" + arm, pin)
    folder = ROOT / arm
    if meta["arm"] != arm or set(meta["files"]) != set(FILES):
        raise ValueError("Incomplete scan output")
    packet = c.check(folder / FILES[1], meta["files"][FILES[1]])
    rows = list(c.consume(folder / FILES[0], meta["files"][FILES[0]]))
    expected = {(i, v) for i in range(256) for v in c.VIEWS}
    if len(rows) != 768 or {(x["row"], x["view"]) for x in rows} != expected:
        raise ValueError("Missing original, substituted or typed response")
    return meta, packet, rows


def verify(cache, arm, pin, models, bindings):
    meta, packet, rows = read(arm, pin)
    assert meta["bindings"] == bindings and meta["weights"] == models.get(arm, {}).get(
        "weights"
    )
    groups = r.plan(cache.turns)
    assert meta["order"] == r.order(groups)
    seen = set()
    stops = Counter()
    count = 0
    k = 0
    with ZipFile(packet) as z:
        for j, g in enumerate(groups):
            for q in g:
                row = rows[k]
                need = prompt_address(cache, q, j)
                assert need == {key: row[key] for key in need}
                out = r.replay(z, row, seen)
                stops[out.stop] += 1
                count += len(out.feedback)
                k += 1
        assert k == len(rows) and len(seen) == len(z.infolist()) == meta["seen"]
    assert count == meta["decisions"]
    return dict(requests=k, decisions=count, stops=stops, packets=len(seen))


def seal(*pins):
    clock = c.start()
    dest = fit.fresh("scans/freeze")
    bindings, models = bind(*pins[:4])
    receipts = dict(zip(ARMS, pins[4:], strict=True))
    results = {}
    with scans.Scans(pins[0]) as cache:
        for arm, h in receipts.items():
            results[arm] = verify(cache, arm, h, models, bindings)
            print("verified", arm, results[arm], flush=True)
    for arm, h in receipts.items():
        read(arm, h)
        bindings[str(fit.E / "scans" / (arm + ".json"))] = h
    c.verify(bindings)
    print(
        "closed",
        c.save(
            dest,
            dict(
                receipts=receipts,
                replay=results,
                bindings=bindings,
                sources=pins[0],
                cost=c.cost(clock),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
