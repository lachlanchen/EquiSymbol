"""Release a sparse reader checkout bound to the authenticated page experiment."""

from pathlib import Path
import sys

from equisymbol import open_volume as v
from research.visual_values import release, study as m
from research.visual_dialogue import common as c
from . import study as s

PROTOCOL = s.A / "pdf_protocol.md"
PROTOCOL_SHA = "ec50bb6efed220fce2793db9a77de678f6793211f86dcf6845c0015af0bef213"
LIST = Path("ilm-volume-files.txt")
DEPS = Path("requirements-volume.txt")


def listing():
    items = set(release.LIST.read_text().splitlines())
    more = [
        s.M,
        Path("equisymbol/open_volume.py"),
        Path("equisymbol/volume_room.py"),
        Path("equisymbol/ilm_ui/volume.css"),
        Path("equisymbol/ilm_ui/volume.js"),
        s.WEIGHTS,
        DEPS,
        LIST,
    ]
    for name in more:
        if name != LIST and (not name.is_file() or name.is_symlink()):
            raise ValueError(str(name))
        items.add("/" + str(name))
    return ("\n".join(sorted(items)) + "\n").encode()


def main(recount, result, weights, package):
    t = s.begin("delivery")
    c.check(PROTOCOL, PROTOCOL_SHA)
    passed = s.read("recount", recount)
    assert passed["result"] == result and passed["passed"]
    score = s.read("result", result)
    closure = s.read("sealed", score["sealed"])
    assert closure["verified"]
    assert s.read("rank", closure["rank"])["fit"] == weights
    fit = s.read("fit", weights)
    assert fit["weights"] == v.WEIGHT and s.WEIGHTS == v.PATH
    c.check(v.PATH, v.WEIGHT)
    assert m.read("package", package)["listing"] == c.sha(release.LIST)
    saved = c.install(LIST, lambda out: out.write(listing()))
    output = s.bind(
        PROTOCOL,
        s.R / "delivery.py",
        release.LIST,
        m.path("package"),
        "research/visual_values/release.py",
        "research/visual_values/study.py",
        s.path("fit"),
        s.path("recount"),
        s.path("result"),
        *(Path(x[1:]) for x in LIST.read_text().splitlines()),
    )
    s.publish(
        "delivery",
        t,
        output,
        result=result,
        recount=recount,
        package=package,
        fit=weights,
        weights=v.WEIGHT,
        listing=saved,
        rank_test=score["retrieval_pass"],
        answer_test=score["joint_pass"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
