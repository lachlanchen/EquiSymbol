"""Check the new routes and their complete arguments without binding a second port."""

from __future__ import annotations

from hashlib import sha256
import json
import os
import sys
from time import perf_counter

from radial import stream_ink_desk as ui
from research import check_ink_desk as desk
from research.check_ilm_workspace_start import HOME
from research.glyph_law import inputs
from research.stream_legend import read, write, sha


ENDPOINTS = ("/writer", "/writer.css", "/writer.js")
COHORTS = ("base", "future", "quotation")
LAUNCH = desk.PUBLIC / "launch.json"
OPTIONS = desk.LOCAL / "writers.json"


def enrolled(seals):
    profile_list = []
    report = []
    for kind, pin in seals.items():
        file = desk.PUBLIC / (kind + ".json")
        proof = desk.qd.checked(file, pin)
        assert proof["mode"] == kind and proof["registration"] == desk.PROTOCOL
        assert proof["code"] == {f: sha(f) for f in desk.CODE}
        root = desk.LOCAL / kind
        assert proof["private"] == {f.name: sha(f) for f in root.glob("*.json")}
        choices = read(root / "models.json")
        for candidate, name in zip(choices, desk.OPTIONS[kind], strict=True):
            actual = proof["arms"][name]
            assert actual["profile"]["name"].lower() == name
            profile_list.append(candidate)
            report.append(actual["profile"])
    assert len({p["id"] for p in report}) == len(report)
    return profile_list, report


def main(previous, receipts, args):
    t = perf_counter()
    cg = inputs.bounds(8, False)
    if LAUNCH.exists():
        raise FileExistsError(LAUNCH)
    old = desk.qd.checked(HOME / "expected.json", previous)
    assert old["argv"] == sha256(json.dumps(args).encode()).hexdigest()
    mapping = dict(zip(COHORTS, receipts, strict=True))
    profiles, expected = enrolled(mapping)
    if OPTIONS.exists():
        assert read(OPTIONS) == profiles
    else:
        write(OPTIONS, profiles)
    os.environ["EQUISYMBOL_INK_WRITERS"] = str(OPTIONS.resolve(strict=True))
    ui.install()
    base = ui.library.current.base
    seen = []

    class Check:
        def __init__(self, app, port):
            assert (
                isinstance(app, ui.Desk)
                and port == 8180
                and app.status()["fingerprint"] == old["existing"]
            )
            self.server_address = ("127.0.0.1", port)
            old_pages = old["loaded"][0]["pages"]
            assert {k: sha(base.UI[k][1]) for k in old_pages} == old_pages
            responses = []
            try:
                app.handle(
                    dict(op="workbench", method="prepare", question=dict(parts=[dict(text="水")])),
                    responses.append,
                )
                app.handle(dict(op="inkwriter", method="catalogue"), responses.append)
                assert len(responses) == 2 and responses[0]["question"]["letters"] == ["水"]
                assert responses[1] == dict(event="inkwriters", profiles=expected)
                # Do not permit names absent from the signed list. Probe the
                # public route with an actual continuation writer.
                selected = next(k for k in expected if k["name"] == "Shared")
                app.handle(
                    dict(
                        op="inkwriter",
                        method="write",
                        model=selected["id"],
                        question=dict(parts=[dict(text=desk.QUESTION)]),
                        limit=48,
                        anonymous=True,
                    ),
                    responses.append,
                )
                real = read(desk.LOCAL / "base" / "shared-hidden.json")
                assert {k: v for k, v in responses[-1].items() if k != "timing"} == {
                    k: v for k, v in real.items() if k != "timing"
                }
            finally:
                app.bench.pipe.pages.close()
            seen.append(
                dict(
                    address=self.server_address,
                    old_pages=old_pages,
                    pages={k: sha(base.UI[k][1]) for k in ENDPOINTS},
                    probe=selected["id"],
                )
            )

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def serve_forever(self):
            return None

    base.Loopback = Check
    sys.argv = [sys.argv[0], *args]
    base.main()
    assert len(seen) == 1
    cost = inputs.receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 3600
    write(
        LAUNCH,
        dict(
            previous=previous,
            cohorts=mapping,
            model=old["existing"],
            argv=old["argv"],
            profiles=expected,
            catalogue=sha(OPTIONS),
            loaded=seen[0],
            code=sha(__file__),
            cost=cost,
        ),
    )
    print("terminal", sha(LAUNCH), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:5], sys.argv[5:])
