"""Reproduce the browser's visible examples and carry a new drawing through the answer."""

from __future__ import annotations

from base64 import b64decode, b64encode
from hashlib import sha256
import json
from pathlib import Path

from equisymbol import study
from equisymbol.visible_reply import Carrier
from radial.stream_folio import Folio
from .browser import PUBLIC, DOC, QUESTION

RECORD = "32f0798e5665168ce017fbf8619da7a3b03f27bfd496139cea0c61d83322f16d"
HERE = study.EVIDENCE / "visual-phrases/study"


def key(raw):
    return sha256(raw).hexdigest()


def check(file, expected):
    raw = file.read_bytes()
    if key(raw) != expected:
        raise ValueError("Unexpected input at " + str(file))
    return raw


def archive(app, control):
    comparisons = control["checks"]["calls"]
    files = {}
    readings = {}

    def preserve(name, stream, trace=None):
        raw = b64decode(stream["packet"], validate=True)
        s = Carrier.receive(app.joint, raw)
        assert key(raw) == stream["sha256"] and s.ink.fingerprint == stream["fingerprint"]
        if trace is not None:
            i, role = trace
            prev = comparisons[i]["streams"][role]
            assert prev["fingerprint"] == s.ink.fingerprint and prev["packet"] == key(raw)
        png = s.ink.framed(columns=len(s.ink))
        recovered = Folio.read(png).strip_labels()
        assert recovered == s.ink
        again = Carrier.make(app.joint, recovered)
        assert again.payload == s.payload
        files[name + ".eqg"] = raw
        files[name + ".png"] = png
        readings[name] = dict(
            sha256=key(raw),
            png=key(png),
            fingerprint=s.ink.fingerprint,
            marks=len(s.ink),
            bytes=len(raw),
            opaque=len(s.unidentified),
            text=stream["text"],
            trace=trace,
            ordered=list(stream["order"]),
        )
        return s.ink

    def submit(task, **params):
        return app.submit(dict(op=task, **params))

    def locate(reply, question, label):
        result = submit("find", revision=reply["revision"], question={"text": question})
        assert result["status"] == "ok" and result["stop"] == "interval"
        readings[label] = {"interval": [result["start"], result["end"]], "stop": result["stop"]}
        return result["streams"]

    def png(path):
        return b64encode((PUBLIC / path).read_bytes()).decode("ascii")

    name = "Who wore a coat?"
    first = submit("load", source={"image": png("print.png")})
    orig = preserve("original", first["streams"]["observed"], (1, "observed"))
    page = preserve("working", first["streams"]["page"], (1, "page"))
    earlier = locate(first, name, "before")
    before = preserve("answer", earlier["answer"], (2, "answer"))
    preserve("evidence", earlier["evidence"], (2, "evidence"))
    changed = submit("revise", revision=first["revision"], at=2, put={"mark": png("mark.png")})
    assert changed["streams"]["observed"]["fingerprint"] == orig.fingerprint
    amended = preserve("marked", changed["streams"]["page"], (3, "page"))
    assert [i for i, (m, n) in enumerate(zip(page.cells, amended.cells, strict=True)) if m != n] == [2]
    after = locate(changed, name, "after")
    later = preserve("selection", after["answer"])
    preserve("source_cut", after["evidence"])
    p, q = readings["after"]["interval"]
    assert later == amended.take(range(p, q))
    assert before == page.take(range(*readings["before"]["interval"]))
    trial = submit("load", source={"packet": after["answer"]["packet"]})
    assert trial["streams"]["page"]["fingerprint"] == later.fingerprint
    typed = submit("load", source={"text": DOC})
    reply = locate(typed, QUESTION, "chinese")
    preserve("han", reply["answer"], (9, "answer"))
    assert reply["answer"]["sha256"] == comparisons[12]["streams"]["answer"]["packet"]
    return files, readings


def main(dest):
    if not __debug__:
        raise ValueError("Run with checks")
    receipt = json.loads(check(HERE / "browser.json", RECORD))
    for f, pin in receipt["code"].items():
        check(Path(f), pin)
    flags = "--manifest .local/stream-v1/visual-phrases/bound/model.json --sha256 93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc --cpu-proof 1c9cc5d35c753688fcbf8b0a0e7ba4ec443c36297c231a08c8691ad5b1d5e8e4"
    active = study.workspace(study.parser().parse_args(flags.split()))
    try:
        assert receipt["model"]["digest"] == active.info["digest"]
        files, readings = archive(active, receipt)
    finally:
        active.close()
    record = dict(
        browser=RECORD,
        code=key(Path(__file__).read_bytes()),
        streams=readings,
        inputs={name: key((PUBLIC / name).read_bytes()) for name in ["print.png", "mark.png"]},
    )
    files["examples.json"] = (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode()
    if dest.exists():
        for file, data in files.items():
            assert (dest / file).read_bytes() == data
    else:
        dest.mkdir()
        for file, data in files.items():
            (dest / file).write_bytes(data)
    print(key(files["examples.json"]))
    print(
        {
            k: (v["interval"] if "interval" in v else [v["marks"], v["opaque"], v["text"]])
            for k, v in readings.items()
        }
    )


if __name__ == "__main__":
    main(HERE / "streams")
