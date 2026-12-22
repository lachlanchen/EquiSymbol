"""Reissue the earliest outcomes of the public census using the installable CPU reader."""

from base64 import b64decode
from collections import Counter
from html.parser import HTMLParser
import json
import sys
import os
import subprocess
from time import perf_counter
from equisymbol import ask_form as api
from equisymbol.visual_dialogue import reading, ink
from radial.stream_folio import png
from radial.ilm.tokens import vocabulary
from . import study as s
from .study import c

DIR = s.A / "examples"


class Review(HTMLParser):
    def __init__(self):
        super().__init__()
        self.img = []
        self.downloads = {}
        self.links = []

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag == "img":
            self.img.append(
                c.digest(b64decode(d["src"].partition(",")[2], validate=True))
            )
        if tag == "a":
            h = d["href"]
            if "download" in d:
                self.downloads[d["download"]] = c.digest(
                    b64decode(h.partition(",")[2], validate=True)
                )
            else:
                if not h.startswith("https://commons.wikimedia.org/wiki/File:"):
                    raise ValueError("Unexpected link")
                self.links.append(h)


def generated(path):
    record = c.read(path / "result.json")
    for k, d in record["files"].items():
        c.check(path / k, d)
    physical = reading.folder(path / "input").picture()
    assert ink.visual_hash(physical) == record["request"]
    panel = Review()
    panel.feed((path / "index.html").read_text())
    panel.close()
    offered = record["status"] == "quoted"
    expected = {k: v for k, v in record["files"].items() if k.startswith("answer.")}
    assert expected == panel.downloads and bool(expected) == offered
    assert sorted(panel.img) == sorted(
        v
        for k, v in record["files"].items()
        if not k.startswith("input/") and k.endswith(".png")
    )
    assert panel.links == [y["page"] for x in record["sources"] for y in x["entries"]]
    if offered:
        (g,) = reading.opaque((path / "answer.eqg").read_bytes()).cells
        assert (
            g.digest == record["ink"]
            and c.digest(png(g.original())) == expected["answer.png"]
        )
    return record


def specimen(y):
    labels = ["first"]
    if y["sent"]["strongest"]:
        labels.append("right" if y["correct"]["strongest"] else "wrong")
        if not y["available"]:
            labels.append("false-return")
    elif y["decisions"]["strongest"] == "declined":
        if y["correct"]["strongest"]:
            labels.append("declined")
        if y["available"]:
            labels.append("declined-present")
        if y["correct"]["raw"]:
            labels.append("lost")
    if not y["opened"]:
        labels.append("opening-failure")
    if y["sent"]["strongest"] != y["sent"]["pooled"]:
        labels.append("extra-decline")
    return labels


def select(source, output, result):
    cases = {}
    selected = set()
    for i, (x, r, y) in enumerate(
        zip(
            c.consume(s.REQUESTS, source["files"]["questions"]),
            c.consume(s.LOG, output["files"]["outputs"]),
            c.consume(s.RESULTS, result["decisions"]),
            strict=True,
        )
    ):
        group = x["language"] + ("-photo" if x["damage"] else "-print")
        classes = [group + "-" + k for k in specimen(y)]
        first = [k for k in classes if k not in selected]
        if first:
            cases[i] = (x, r["reply"], y, first)
            selected.update(first)
    return cases


def compare(path, r, guard):
    a = generated(path)
    assert (a["title"], a["page"], a["choices"], a["options"]) == (
        r["title"],
        r["sheet"],
        r["logits"],
        r["guard"],
    )
    assert a["status"] == r["guard"]["decision"][guard]
    if a["status"] == "quoted":
        assert (
            a["ink"] == r["mark"] and a["box"] == r["box"] and a["index"] == r["slot"]
        )
        for k, v in r["files"].items():
            assert a["files"][k] == v
    return a


def routes(d, q):
    text = q["query"]
    d.mkdir(parents=True, exist_ok=True)
    stream = reading.take(text)
    (d / "ask.eqg").write_bytes(stream.assets()["glyphs.eqg"])
    (d / "question.png").write_bytes(png(stream.picture()))
    (d / "tokens.json").write_text(
        json.dumps(dict(vocabulary="native", ids=vocabulary().encode(text)))
    )
    return dict(
        text=text,
        tokens=str(d / "tokens.json"),
        glyphs=str(d / "ask.eqg"),
        image=str(d / "question.png"),
        layout=str(d / "image" / "input"),
    )


def outside(examples):
    record = []
    for index, (x, r, y, _) in examples.items():
        if (not x["damage"] and y["available"] and y["correct"]["strongest"]) or (
            not x["damage"] and not y["available"] and y["correct"]["strongest"]
        ):
            tag = x["language"] + ("-returned" if y["available"] else "-declined")
            if any(a["tag"] == tag for a in record):
                continue
            d = s.W / "external" / os.environ["INVOCATION_ID"] / tag
            for k, v in routes(d, x).items():
                out = d / k
                start = perf_counter()
                cmd = [
                    sys.executable,
                    "-m",
                    "equisymbol.ask_form",
                    "--" + k,
                    v,
                    "--out",
                    str(out),
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                elapsed = perf_counter() - start
                a = compare(out, r, "strongest")
                assert a["request"] == x["image"]
                record.append(
                    dict(
                        tag=tag,
                        index=index,
                        route=k,
                        seconds=elapsed,
                        kind=a["status"],
                        ink=a["ink"],
                    )
                )
    return record


def run(pin):
    t = s.start("service")
    audit, b = s.read("recount", pin)
    result, _ = s.read("result", audit["result"])
    output, _ = s.read("issue", result["issue"])
    data, _ = s.read("source", output["source"])
    selected = select(data, output, result)
    doc = []
    counts = Counter()
    model = api.Reader.load()
    for i, (x, r, y, first) in selected.items():
        fixture = DIR / f"{i:05d}"
        fixture.mkdir(parents=True)
        (fixture / "ask.txt").write_text(x["query"] + "\n")
        stream = reading.take(x["query"])
        if x["damage"]:
            question = ink.snapshot(x["query"], serif=True, damage=x["damage"])
            (fixture / "ask.png").write_bytes(png(question))
            stream = reading.take(
                png(question),
                detector=api.public.layout.detector(
                    path=api.public.ROOT / api.public.FILES[2]
                ),
            )
        assert ink.visual_hash(stream.picture()) == x["image"]
        items = {}
        for k in ("raw", "strongest", "pooled"):
            out = fixture / k
            reply = model.read(stream, k)
            reply.write(out)
            a = compare(out, r, k)
            items[k] = dict(status=a["status"], correct=y["correct"][k], ink=a["ink"])
            counts[k] += 1
        doc.append(
            dict(
                index=i,
                first=first,
                language=x["language"],
                damage=x["damage"],
                query=x["query"],
                available=y["available"],
                opened=y["opened"],
                arms=items,
            )
        )
    raw = outside(selected)
    b |= c.pins(["equisymbol/ask_form.py", "equisymbol/form_receipt.css"])
    archive = c.pins([p for p in sorted(DIR.rglob("*")) if p.is_file()])
    s.end(
        "service",
        t,
        b,
        recount=pin,
        specimens=doc,
        cli=raw,
        checks=counts,
        assets=archive,
        paths=len(archive),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
