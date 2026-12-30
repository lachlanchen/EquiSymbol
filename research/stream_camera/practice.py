"""CPU-only engineering exercise before measuring either collection."""

import sys
from io import BytesIO
from zipfile import ZipFile
from playwright.sync_api import sync_playwright
import torch
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from . import emit as e, seal, study as s, render as r
from .study import c

PAGE = (
    "New bridge opens on Tuesday\n"
    "A riverside path follows the canal. It connects the market with the railway station. "
    "A footbridge over the stream will open to cyclists on Tuesday. Work took six months. "
    "The council set aside 18,000 pounds for lighting and another 9,000 pounds for signs."
)
QUESTIONS = ["On what day will the footbridge open?", "How long did it take to build?"]


def preview(base, new, screens):
    checks = []
    trial = dict(id="local", ordinal=0)
    for face, shots in screens.items():
        for arm in ("stream", "typed", "region", "displaced", "clean"):
            original = shots[0] if arm != "clean" else PAGE.replace("\n", " ")
            queries = QUESTIONS if arm in ("clean", "typed") else shots[1:]
            request = (trial, face, arm, original, queries)
            engine = new if arm not in ("clean", "region") else base
            data = {}

            def add(blob, small=False):
                key = c.digest(blob)
                data[key] = blob
                return key

            result = e.run_case(engine, *request, add, lambda: None)
            mem = BytesIO()
            with ZipFile(mem, "w") as out:
                for key, v in data.items():
                    out.writestr(key, v)
            with ZipFile(mem) as arc:
                validator = seal.Packets(arc)
                validator.run(request, result, seal.bank())
                assert set(data) == validator.keys
            status = [p["stop"] for p in result["events"]]
            print(face, arm, status, flush=True)
            if arm in ("clean", "stream"):
                assert status == ["complete", "complete"]
                turn = result["events"][0]
                # Use the actual page and question packets again as the entire new request.
                fresh = new.open(data[turn["page"]["sha"]])
                for prev in result["events"]:
                    out = fresh.ask(data[prev["question"]["sha"]]).output
                    assert (out.left, out.right, out.word) == (
                        prev["start"],
                        prev["end"],
                        prev["word"],
                    )
                    assert c.digest(out.packets()[1].payload) == prev["answer"]["sha"]
                    z = Carrier.receive(lexicon(), out.packets()[1].payload)
                    assert z.ink == out.visible
            checks.append(dict(face=face, arm=arm, counts=validator.n, status=status))
    return checks


def main(pin):
    t, b = s.begin("practice", *e.bindings(pin), s.R / "practice.py", s.R / "seal.py")
    torch.set_num_threads(1)
    with sync_playwright() as api:
        browser = api.chromium.launch(headless=True)
        screens = {}
        try:
            for face in r.VIEWS:
                pg = r.open_face(browser, face)
                screens[face] = [r.capture(pg, text)[0] for text in (PAGE, *QUESTIONS)]
                pg.close()
                assert all(screens[face])
        finally:
            browser.close()
    checks = preview(*e.native("cpu"), screens)
    s.finish(
        "practice",
        t,
        b,
        render=pin,
        shots={k: list(map(c.digest, v)) for k, v in screens.items()},
        checks=checks,
        verified=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
