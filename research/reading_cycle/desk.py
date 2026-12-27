"""Reopen new, author-supplied notices through the reader and local HTTP interface."""

from base64 import b64decode
from contextlib import contextmanager
from http.client import HTTPConnection
import json
from pathlib import Path
from threading import Thread
import sys

import torch

from equisymbol import leaf, logic
from equisymbol.leaf.server import Application
from equisymbol.branches import forms
from research.branch_reading.seal import verify
from . import study as a
from .study import c

BRIDGE = "d3cd31dc1c1f3829de09bdf962d4dd8752876a2281327685747b2fa9da2a817c"
FIELDS = ("answer.eqg", "answer.png", "selection.png", "source.png", "sheet.eqs")


@contextmanager
def http(desk):
    with Application(desk, 0) as app:
        host = app.host
        server = Thread(target=app.serve_forever, daemon=True)
        server.start()
        try:

            def request(data=None):
                with_http = HTTPConnection(host, timeout=60)
                try:
                    if data is None:
                        with_http.request("GET", "/model")
                    else:
                        with_http.request(
                            "POST",
                            "/read",
                            body=json.dumps(data),
                            headers={
                                "Origin": "http://" + host,
                                "Content-Type": "application/json",
                            },
                        )
                    response = with_http.getresponse()
                    assert response.status == 200, response.status
                    return json.loads(response.read())
                finally:
                    with_http.close()

            assert request() == desk.stamp
            yield request
        finally:
            app.shutdown()
            server.join()


def field(x):
    return dict(kind="text", value=x)


def trial(desk, cards, ask=None):
    rows = []
    images = {}
    for i, p in enumerate(cards["pages"]):
        for j, q in enumerate(cards["questions"]):
            options = cards["options"]
            expected = options.index(cards["correct_first_to_last"][i][j])
            for k in (0, 1):
                picture, bands = forms.print_page([p, q, *options], k)
                result = desk.read(p, q, options, fixed=k == 0)
                report = result.report
                hashes = report["hashes"]
                index = report.get("ordinal", 0) - 1
                rec = dict(
                    page=i,
                    question=j,
                    print=k,
                    expected=expected,
                    choice=index,
                    right_index=index == expected,
                    complete_ink=False,
                    correct=False,
                    status=report["status"],
                    ms=report["ms"],
                    hashes={},
                )
                if report["status"] == "complete":
                    assert (
                        leaf.photo(result.files["source.png"]).tobytes()
                        == picture.tobytes()
                    )
                    assert report["decision"]["choice"] == index
                    for name in FIELDS:
                        if name not in hashes:
                            continue
                        data = result.files[name]
                        assert c.digest(data) == hashes[name]
                        rec["hashes"][name] = hashes[name]
                        images[hashes[name] + Path(name).suffix] = data
                    rec["complete_ink"] = verify(
                        dict(
                            report["decision"],
                            packet=hashes["answer.eqg"],
                            answer=hashes["answer.png"],
                        ),
                        picture,
                        bands,
                        lambda sha, ext: images[sha + ext],
                        "full",
                    )
                    rec["correct"] = rec["right_index"] and rec["complete_ink"]
                if ask is not None:

                    def compare(value):
                        same = result.report.get("ordinal") == value.report.get(
                            "ordinal"
                        )
                        returned = value.report["hashes"]
                        return dict(
                            status=value.report["status"],
                            same_choice=same,
                            same_marks=all(
                                n in returned and returned[n] == hashes.get(n)
                                for n in ("answer.eqg", "answer.png")
                            ),
                            same_image="source.png" in returned
                            and returned["source.png"] == hashes.get("source.png"),
                        )

                    rec["picture"] = compare(desk.read(picture))
                    if "sheet.eqs" in hashes:
                        rec["tape"] = compare(desk.read(result.files["sheet.eqs"]))
                    returned = ask(
                        dict(
                            passage=field(p),
                            ask=field(q),
                            options=list(map(field, options)),
                            fixed=k == 0,
                        )
                    )
                    assert returned["report"]["hashes"] == hashes
                    assert returned["report"]["status"] == report["status"]
                    assert returned["report"].get("ordinal") == report.get("ordinal")
                    for n, h in hashes.items():
                        assert (
                            c.digest(b64decode(returned["files"][n], validate=True))
                            == h
                        )
                    rec["http"] = True
                rows.append(rec)
    assert len(rows) == 8
    return dict(
        identity=desk.stamp, examples=rows, correct=sum(r["correct"] for r in rows)
    ), images


def main(pin):
    assert pin == logic.AUDIT and pin
    root = Path("equisymbol")
    public = c.check(a.A / "bridge.json", BRIDGE)
    t, bound = a.begin(
        "desk",
        a.R / "desk.py",
        public,
        a.path("recount"),
        a.path("result"),
        a.path("seal"),
        a.path("write"),
        *(a.path(k) for k in a.STUDENTS),
        a.b.R / "seal.py",
        root / "logic.py",
        root / "united.py",
        *(
            root / "leaf" / f
            for f in ["__init__.py", "server.py", "__main__.py", "release.py"]
        ),
        root / "quotes/__init__.py",
        root / "branches/forms.py",
        root / "branches/sheet.py",
    )
    assert a.read("recount", pin)["verified"]
    cards = c.read(public, BRIDGE)
    torch.set_num_threads(1)
    reports = {}
    media = {}
    for arm in a.ARMS:
        desk = (
            leaf.restore(study=True)
            if arm == "transfer"
            else logic.restore(arm, study=True)
        )
        if arm == "cycle":
            with http(desk) as send:
                out, figs = trial(desk, cards, send)
        else:
            out, figs = trial(desk, cards)
        media.update(figs)
        reports[arm] = out
        print(arm, out["correct"], "of", len(out["examples"]), flush=True)
        del desk
    files = {
        n: c.install(a.A / "bridge" / n, lambda f: f.write(data))
        for n, data in media.items()
    }
    assert all(h == n.split(".")[0] for n, h in files.items())
    a.emit("desk", t, bound, recount=pin, fields=BRIDGE, readers=reports, files=files)


if __name__ == "__main__":
    main(*sys.argv[1:])
