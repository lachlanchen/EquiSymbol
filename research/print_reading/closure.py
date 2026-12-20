"""Close all methods together. Validate the camera, enrollment and true output marks."""

from collections import Counter
from zipfile import ZipFile
import sys
from . import collect as run
from .collect import C, E, c, q, s, fit, output, START, FILES, device


def key(row):
    return row["id"], row["view"]


def path(stage):
    run.mode(stage)
    return E / ("freeze-" + stage + ".json")


def files(stage, arm, pin):
    dest, folder = run.locations(stage, arm)
    meta = c.read(dest, pin)
    c.verify(meta["bindings"])
    assert (meta["stage"], meta["arm"]) == (stage, arm)
    assert set(meta["files"]) == set(FILES)
    for name, h in meta["files"].items():
        c.check(folder / name, h)
    return meta, folder


def records(closed, arm):
    meta, folder = files(closed["stage"], arm, closed["outputs"][arm])
    assert meta["camera"] == closed["camera"] and meta["choices"] == closed["choices"]
    return c.consume(folder / FILES[0], meta["files"][FILES[0]])


def validate(stage, arm, h, started, cam, decision, proc):
    data, folder = files(stage, arm, h)
    assert (
        data["camera"] == cam
        and data["choices"] == decision
        and data["weights"] == started["weights"]
    )
    assert data["bindings"] == run.bindings(stage, cam, decision)
    assert data["gpu"]["base"] == started["gpu"]["base"]
    sources, archive, typed = run.data(stage, arm, cam)
    rows = c.consume(folder / FILES[0], data["files"][FILES[0]])
    times = list(c.consume(folder / FILES[1], data["files"][FILES[1]]))
    seen = set()
    ordered = []
    fallbacks = Counter()
    shapes = set()
    stops = Counter()
    with ZipFile(archive) as src, ZipFile(folder / FILES[2]) as out:
        for j, (group, clock) in enumerate(
            zip(run.plan(sources, arm), times, strict=True)
        ):
            lengths = []
            actions = 0
            for item in group:
                row = next(rows)
                expected = run.identify(item, arm)
                req, effective, why = run.chosen(proc, src, item, arm, typed)
                expected.update(
                    batch=j, prompt=s.prior.info(req), effective=effective, fallback=why
                )
                assert all(row[k] == v for k, v in expected.items())
                assert key(row) not in seen
                seen.add(key(row))
                ordered.append(key(row))
                if why is not None:
                    fallbacks[why] += 1
                answer = output.replay(out, row, shapes)
                lengths.append(len(req.ids))
                actions += len(answer.feedback)
                stops[answer.stop] += 1
            assert clock["batch"] == j and clock["n"] == len(group)
            assert (clock["prefix"], clock["padded"], clock["decisions"]) == (
                sum(lengths),
                max(lengths) * len(group),
                actions,
            )
        assert set(out.namelist()) == {u + ".eqg" for u in shapes}
        assert len(shapes) == len(out.namelist()) == data["packets"]
    assert next(rows, None) is None and data["n"] == len(ordered)
    assert len(times) == data["batches"] and all(
        sum(t[k] for t in times) == v for k, v in data["sums"].items()
    )
    return dict(
        order=c.digest(c.orjson.dumps(ordered)),
        n=len(ordered),
        stops=stops,
        fallback=fallbacks,
    )


def close(stage, cam, decision, *pins):
    tick = c.start()
    dest = path(stage)
    if dest.exists():
        raise FileExistsError(dest)
    outputs = dict(zip(run.mode(stage), pins, strict=True))
    refs = {str(run.locations(stage, k)[0]): h for k, h in outputs.items()}
    refs.update({**run.bindings(stage, cam, decision), **c.pins([C / "closure.py"])})
    c.verify(refs)
    started = fit.check_arm("predict", START)
    proc = device.pp.processor()
    checks = {}
    for arm, pin in outputs.items():
        checks[arm] = validate(stage, arm, pin, started, cam, decision, proc)
        print("checked", arm, checks[arm], flush=True)
    assert len({checks[arm]["order"] for arm in q.VIEWS}) == 1
    assert not checks["photo"]["fallback"]
    c.verify(refs)
    release = dict(
        stage=stage,
        camera=cam,
        model=START,
        outputs=outputs,
        choices=decision,
        checks=checks,
        bindings=refs,
        cost=c.cost(tick),
    )
    print("closed", stage, c.save(dest, release))


def verified(stage, pin):
    if not pin:
        raise ValueError("An external all-output digest is required")
    obj = c.read(path(stage), pin)
    assert obj["stage"] == stage and obj["model"] == START
    assert set(obj["outputs"]) == set(run.mode(stage))
    c.verify(obj["bindings"])
    for k, v in obj["outputs"].items():
        meta, _ = files(stage, k, v)
        assert meta["camera"] == obj["camera"] and meta["choices"] == obj["choices"]
        assert obj["checks"][k]["n"] == meta["n"]
    return obj


if __name__ == "__main__":
    close(*sys.argv[1:])
