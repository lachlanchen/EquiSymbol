"""A long answer must close, even when its prefix has every requested character."""

from copy import deepcopy
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from PIL import Image
import pytest

from equisymbol.visual_dialogue import surface
from equisymbol.document_eye import companion
from research.mark_transfer import grade, recount, write, seal, study


def test_replay_every_step():
    pen = surface.Surface()
    letter = pen.index.joint.alphabet.encode("A")[0]
    y = np.zeros(surface.SIZE, np.float32)
    for code in 96 * [letter] + [151645]:
        y[code] = 1
        assert pen.step(y) == code
        y[code] = 0
    output = pen.finish()
    packet = companion.Written(
        output, dict(limit=256), Image.new("RGB", (256, 128), "white")
    )
    item, files = packet.export()
    data = BytesIO()
    with ZipFile(data, "w") as bank:
        for name in write.CORE:
            bank.writestr("ink/" + name, files[name])
    item["files"].pop("view.png")
    item = study.c.orjson.loads(study.c.orjson.dumps(item))
    with ZipFile(data) as album:
        previous = seal.replay(item, album, "ink")
        assert previous["text"] == output.text and previous["stop"] == "cap"
        assert grade.grade(previous, output.text)["normalized"] == 0
        assert grade.grade(item["answer"], output.text)["normalized"] == 1
        broken = deepcopy(item)
        broken["answer"]["feedback"][85] += 1
        with pytest.raises(AssertionError):
            seal.replay(broken, album, "ink")


def test_ranking_and_independent_recount():
    def counts(text):
        d = dict(text=text, valid=True, stop="close", feedback=[1, 2, 3])
        return grade.grade(d, "ABC！") | dict(
            through_output=0.5, front=0.15, total=0.65, writer=0.33333
        )

    rows = []
    for i in range(90):
        arms = {k: counts("AB") for k in grade.ARMS}
        arms["field"] = counts("ABC")
        if i % 2:
            arms["image"] = counts("ABC")
        rows.append(dict(arms=arms))

    def audit():
        main, pairs = grade.summarize(rows)
        r = grade.decision(main, pairs)
        n, delta = recount.resample(
            [item["arms"] for item in rows],
            dict(
                n=len(rows), summary=main, intervals=pairs, decision=r, seed=study.SEED
            ),
        )
        assert n == 44 and delta < 1e-10
        return r["available"]

    assert audit() == "field"
    for case in rows:
        case["arms"]["moved"] = counts("ABC")
    assert audit() == "image"
    for case in rows:
        case["arms"]["ink"] = counts("ABC")
    assert audit() is None


def test_no_flag_leak():
    for i in range(len(study.ARMS)):
        assert sorted(write.rotate(i)) == sorted(study.ARMS)
    assert write.scenario("ink") == ("same", "ink", "on")
    assert write.scenario("other_q") == ("other_q", "field", "on")
    assert write.scenario("moved") == ("same", "field", "moved")
    assert write.scenario("off") == ("same", "field", "off")
    with pytest.raises(KeyError):
        write.scenario("oracle")
