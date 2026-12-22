"""Fresh full-process reload on the first complete batch of every condition."""

from io import BytesIO
from zipfile import ZipFile
import sys
from time import perf_counter

from research.visual_dialogue import common as c, responses
from equisymbol.visual_dialogue import reading_gain as gains
from . import study as s, engine as e, write


def check(net, cache, arm, mode, prior):
    key = write.key(arm, mode)
    entry = prior["conditions"][key]["blocks"][0]
    path = write.root(arm, mode, 0)
    base = c.read(path / "part.json", entry["sha"])
    batches, _ = write.schedule(cache.turns, mode)
    write.validate(base, batches[: write.BEAT], 0, c.digest(prior["signature"] + key))
    batch = batches[0]
    expected = list(c.consume(path / write.RAW, base["files"][write.RAW]))[: len(batch)]
    t = perf_counter()
    memory = BytesIO()
    with ZipFile(memory, "w") as archive:
        got = write.material(net, cache, batch, 0, archive, set())
    elapsed = perf_counter() - t
    if c.orjson.dumps(got, option=c.orjson.OPT_SORT_KEYS) != c.orjson.dumps(
        expected, option=c.orjson.OPT_SORT_KEYS
    ):
        raise ArithmeticError("A projected answer changed on a fresh restore")
    with ZipFile(memory) as fresh, ZipFile(
        c.check(path / write.GALLERY, base["files"][write.GALLERY])
    ) as previous:
        seen = set()
        count = 0
        for row in got:
            ans = responses.replay(fresh, row, seen)
            count += len(ans.decisions)
        for file in fresh.namelist():
            if fresh.read(file) != previous.read(file):
                raise ArithmeticError("A physical packet changed")
    return dict(
        checked=len(got), steps=count, packets=len(seen), wall_s=elapsed, exact=True
    )


def main(pin):
    t = s.begin("repeat", gpu=True)
    prior = s.read("write", pin)
    assert write.signature(prior["bindings"]) == prior["signature"]
    bindings = prior["bindings"] | s.bind(s.path("write"), s.R / "repeat.py")
    fit = s.read("fit", prior["fit"])
    data = prior["data"]
    assert fit["data"] == data
    replay = {}
    gpu = {}
    with e.Pages(data, train=False) as cache, e.loaded(gpu) as net:
        assert gpu["origin"] == fit["gpu"]["origin"]
        for arm, mode in s.KEYS:
            with write.condition(net, arm, fit):
                replay[write.key(arm, mode)] = check(net, cache, arm, mode, prior)
            assert gains.identity(gains.snapshot(net.model)) == gpu["origin"]
    s.publish(
        "repeat",
        t,
        bindings,
        data=data,
        gpu=gpu,
        write=pin,
        conditions=replay,
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
