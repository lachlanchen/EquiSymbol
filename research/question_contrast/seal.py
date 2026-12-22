"""Authenticate every source, rendered reply and per-step readback before grading."""

from collections import Counter
from functools import lru_cache
from zipfile import ZipFile
import sys

from equisymbol.visual_dialogue import surface
from research.visual_dialogue import common as c, responses
from . import study as s, engine as e, write


@lru_cache(maxsize=None)
def fragment(i):
    if i in surface.STOPS:
        return False
    try:
        surface.partner().joint.alphabet.words[i].decode("utf-8", "strict")
        return False
    except UnicodeDecodeError:
        return True


def confirm(where, pin):
    meta = c.read(where / "part.json", pin)
    if set(meta["files"]) != {write.GALLERY, write.RAW}:
        raise ValueError("Wrong file set")
    for file, digest in meta["files"].items():
        c.check(where / file, digest)
    return meta


def all_images(stamp):
    """For later graders. Any corruption of any arm closes both reference joins."""
    file = s.read("sealed", stamp)
    replay = s.read("repeat", file["repeat"])
    receipt = s.read("write", file["write"])
    assert replay["passed"] and replay["write"] == file["write"]
    fit = s.read("fit", receipt["fit"])
    assert fit["data"] == file["data"] == receipt["data"] == replay["data"]
    for name in s.FITS:
        e.state(name, fit)
    for arm, mode in s.KEYS:
        key = write.key(arm, mode)
        if not replay["conditions"][key]["exact"]:
            raise ValueError("Failed restoration")
        entries = receipt["conditions"][key]["blocks"]
        assert [i["sha"] for i in entries] == file["conditions"][key]["parts"]
        for at, entry in enumerate(entries):
            assert entry["first"] == at * write.BEAT
            confirm(write.root(arm, mode, entry["first"]), entry["sha"])
    return file, receipt


def inspect(arm, mode, cache, receipt):
    key = write.key(arm, mode)
    tag = c.digest(receipt["signature"] + key)
    report = receipt["conditions"][key]
    batches, reject = write.schedule(cache.turns, mode)
    assert report["schedule"] == responses.order(batches)
    assert report["input_errors"] == c.digest(c.orjson.dumps(reject))
    seen = set(reject)
    status = Counter(input_error=len(reject))
    ended = Counter()
    languages = Counter(cache.turns[i]["lang"] for i in reject)
    fragments = positions = actions = cells = cases = discord = tied = unidentified = 0
    parts = []
    for at, entry in zip(
        range(0, len(batches), write.BEAT), report["blocks"], strict=True
    ):
        block = batches[at : at + write.BEAT]
        where = write.root(arm, mode, at)
        assert entry["first"] == at
        meta = confirm(where, entry["sha"])
        write.validate(meta, block, at, tag)
        parts.append(entry["sha"])
        rows = c.consume(where / write.RAW, meta["files"][write.RAW])
        tracks = ((num, r) for num, rows0 in enumerate(block, at) for r in rows0)
        assets = set()
        with ZipFile(where / write.GALLERY) as gallery:
            for (num, r), rec in zip(tracks, rows, strict=True):
                origin = write.address(cache.turns, r, num)
                if any(rec[k] != v for k, v in origin.items()) or r.i in seen:
                    raise ValueError("Wrong source or repeated request")
                seen.add(r.i)
                languages[cache.turns[r.i]["lang"]] += 1
                decoded = responses.replay(gallery, rec, assets)
                display = write.display(decoded)
                if rec["display"] != display:
                    raise ValueError("Reassembly changed")
                ended[decoded.stop] += 1
                status[display["status"]] += 1
                fragments += any(fragment(i) for i in decoded.feedback)
                positions += sum(fragment(i) for i in decoded.feedback)
                unidentified += len(decoded.displayed.unidentified)
                discord += rec["marks"] != rec["packet"]
                tied += sum(v.ties > 1 for v in decoded.decisions)
                cells += len(decoded.raw)
                actions += len(decoded.feedback)
                cases += 1
            assert len(assets) == meta["packets"] == len(gallery.namelist())
            assert set(gallery.namelist()) == {x + ".eqg" for x in assets}
    assert cases == report["calls"] and len(reject) == report["failures"]
    assert seen == {i for i, q in enumerate(cache.turns) if mode in q["variants"]}
    return dict(
        cases=len(seen),
        decisions=actions,
        source_errors=len(reject),
        shapes=cells,
        fragments=fragments,
        fragment_steps=positions,
        unidentified_cells=unidentified,
        ties=tied,
        reassemblies=discord,
        status=status,
        stops=ended,
        languages=languages,
        parts=parts,
    )


def main(pin):
    t = s.begin("sealed")
    repeat = s.read("repeat", pin)
    receipt = s.read("write", repeat["write"])
    fit = s.read("fit", receipt["fit"])
    data = repeat["data"]
    ordered = {write.key(*item) for item in s.KEYS}
    assert receipt["signature"] == write.signature(receipt["bindings"])
    assert repeat["passed"] and fit["data"] == data == receipt["data"]
    assert set(receipt["conditions"]) == ordered == set(repeat["conditions"])
    bindings = repeat["bindings"] | s.bind(s.path("repeat"), s.R / "seal.py")
    for name in s.FITS:
        e.state(name, fit)
    out = {}
    with e.Pages(data, train=False) as cache:
        for arm, mode in s.KEYS:
            key = write.key(arm, mode)
            assert repeat["conditions"][key]["exact"]
            out[key] = inspect(arm, mode, cache, receipt)
            print("verified", key, out[key]["cases"], flush=True)
    s.publish(
        "sealed",
        t,
        bindings,
        repeat=pin,
        write=repeat["write"],
        data=data,
        conditions=out,
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
