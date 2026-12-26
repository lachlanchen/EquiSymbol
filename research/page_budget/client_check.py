"""Separate CPU read-back of all inputs, results and links through the public boundary."""

from pathlib import Path
import sys
from equisymbol.language import Source
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import reading_edition, reading
from radial.ilm.tokens import lexicon
from . import study as s
from .study import c


def main(pin):
    t = s.begin("checked")
    d = s.read("edition", pin)
    bound = s.bind(s.R / "client_check.py", s.path("edition"))
    base = s.W / "client"

    def check(f):
        return c.check(base / f, d["files"][Path(f).as_posix()])

    for k in d["files"]:
        check(k)
    assert c.read(check("run.json"))["cases"] == d["cases"]
    sample = c.read(s.PUBLIC / "result.json")
    question = reading.take(sample["question"])
    placed = Source.open(base / "paper")
    transcript = {}
    for row in d["cases"]:
        name = row["name"]
        assert name not in transcript
        folder = base / name
        x = c.read(check(name + "/reply.json"))
        assert x["stop"] == row["stop"]
        for rel, h in x["files"].items():
            assert c.sha(check(name + "/" + rel)) == h
        inputs = Source.open(folder / "source/question")
        if name in ("text", "ids", "glyphs", "photo"):
            if name == "photo":
                assert inputs.image == question.picture()
            else:
                assert inputs.read() == question
            assert Source.open(folder / "source/page") == placed
        if row["packet"] is not None:
            a = check(name + "/answer.eqg")
            assert c.sha(a) == row["packet"]
            packet = Carrier.receive(lexicon(), a.read_bytes())
            assert not packet.corrections
            assert (
                "".join(x if x is not None else "\ufffc" for x in packet.characters)
                == row["text"]
            )
            visual, _ = reading_edition.printed(packet)
            assert check(name + "/answer.png").read_bytes() == visual
        transcript[name] = row
    assert {
        "text",
        "ids",
        "glyphs",
        "photo",
        "boats",
        "translation",
        "illustration",
        "automatic",
    } <= set(transcript)
    for name, file in [("reread", "answer"), ("drawings", "drawings")]:
        if name in transcript:
            assert (
                check(name + "/source/page/glyphs.eqg").read_bytes()
                == check("illustration/" + file + ".eqg").read_bytes()
            )
    assert len({transcript[k]["packet"] for k in ("text", "ids", "glyphs")}) == 1
    agreement = {
        k: transcript[k]["packet"] == sample["packet"]
        for k in ("text", "ids", "glyphs", "photo")
    }
    s.publish(
        "checked",
        t,
        bound,
        edition=pin,
        requests=len(transcript),
        files=len(d["files"]),
        same_packet_as_browser=agreement,
        can_reread="reread" in transcript,
        can_separate="drawings" in transcript,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
