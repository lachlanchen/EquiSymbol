"""Open only receipts, images and questions. Replay every cut from the actual paper."""

from collections import Counter
from zipfile import ZipFile
import sys
from research.press_test.seal import open_image
from research.reading_refocus.seal import valid
from . import study as s, write
from .study import c


def closed(pin):
    d = s.read("write", pin)
    assert d["base"] == s.BASE and set(d["models"]) == set(s.RUNS)
    fits = write.trained([d["models"][k] for k in s.RUNS])
    pre = s.read("preflight", fits["point1"]["preflight"])
    assert pre["reservation"] == d["reservation"]
    enroll, items = s.sources(d["reservation"])
    assert len(items) == d["articles"] and d["calls"] == len(items) * 2 * len(
        s.FORMS
    ) * len(s.ALL)
    return d, enroll, items


def main(pin):
    t, b = s.begin(
        "seal",
        s.R / "write.py",
        s.R / "seal.py",
        s.path("write"),
        s.cmrc.s.R / "seal.py",
        s.old.R / "seal.py",
    )
    d, enroll, items = closed(pin)
    trace = c.consume(s.W / write.LEDGER, d["files"][write.LEDGER])
    seen = set()
    count = Counter()
    state = Counter()
    paths = Counter()
    with ZipFile(s.asset(enroll, s.IMAGES)) as z, ZipFile(
        s.asset(d, write.PACK)
    ) as out:
        i = 0
        for item in items:
            for q in item["questions"]:
                for form in s.FORMS:
                    image = open_image(s.cmrc.s.take(z, item["media"][form]))
                    grids = []
                    for name in write.cycle(i):
                        h = next(trace)
                        assert all(
                            h[k] == v
                            for k, v in write.address(item, q, form, name).items()
                        )
                        assert h["hashes"] == h["files"] and h["text"] is None
                        blobs = {
                            k: s.cmrc.s.take(out, v) for k, v in h["hashes"].items()
                        }
                        n = valid(image, h, blobs)
                        state[name, h["status"]] += 1
                        count["calls"] += 1
                        count["marks"] += n
                        count["completed"] += int(n > 0)
                        seen.update(h["hashes"].values())
                        if h["auto"] is not None:
                            page, prompt = h["auto"]
                            paths[form, str(page), str(prompt)] += 1
                            if form == "grid":
                                grids.append(c.digest(canonical(h)))
                    if form == "grid":
                        count["identical_grid"] += int(
                            len(grids) == len(s.ALL) and len(set(grids)) == 1
                        )
                        count["grids"] += 1
                    i += 1
            if item["i"] % 16 == 15:
                print(item["i"] + 1, count["calls"], flush=True)
        assert (
            seen == set(out.namelist())
            and len(seen) == len(out.namelist()) == d["entries"]
        )
    assert next(trace, None) is None and count["calls"] == d["calls"]
    assert state == Counter(
        {(k, a): v for k, r in d["statuses"].items() for a, v in r.items()}
    )
    assert count["grids"] == len(items) * 2
    s.finish(
        "seal",
        t,
        b,
        verified=True,
        write=pin,
        reservation=d["reservation"],
        entries=len(seen),
        paths={"/".join(k): v for k, v in paths.items()},
        files=d["files"],
        **count,
    )


def canonical(h):
    import json

    return json.dumps(
        [
            h[k]
            for k in (
                "interval",
                "source",
                "status",
                "files",
                "question_boxes",
                "answer_boxes",
            )
        ],
        sort_keys=True,
        separators=(",", ":"),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
