"""Check a command-line and Python reading chain with real public pages."""

from base64 import b64encode
from pathlib import Path
import hashlib
import json
import subprocess
from tempfile import TemporaryDirectory

import ilm_client as api
from radial.ilm.tokens import vocabulary
from equisymbol.document_eye import conversation, placed
from research.document_eye import browser, check_local as pdf
from . import browser as ui, study as t
from .study import c

INPUT = c.BASE / "document-desk" / "sources"
PLAN = "1d378729c2d32dd18f2079dbe1673ea15157c287e19520d68fba52b14c3559aa"
EXECUTABLE = Path("tools/ilm-read").absolute()
STAGE = "integration"


def saved(folder):
    assert (folder.stat().st_mode & 0o077) == 0
    d = json.loads((folder / "record.json").read_bytes())
    assert "continuation" not in d
    files = {
        f.name: b64encode(f.read_bytes()).decode("ascii")
        for f in folder.iterdir()
        if f.name != "record.json"
    }
    return api._checked(dict(record=d, files=files, seconds=0))


def certify(a):
    r = a.record
    assert r["sha256"] == {k: hashlib.sha256(v).hexdigest() for k, v in a.files.items()}
    if r["mode"] == "discuss":
        assert r["route"] == "vision"
        conversation.replay(r, {k: a.files[k] for k in conversation.CORE})
    for file, blob in a.files.items():
        if file.endswith(".eqg"):
            browser.packet(blob)
        if file.endswith(".eqp"):
            assert placed.pack(placed.unpack(blob)) == blob
    result = a.summary()
    result.pop("seconds")
    return dict(summary=result, sha256=r["sha256"])


def main():
    src = {k: c.check(INPUT / (k + ".png"), v) for k, v in ui.CASES.items()}
    plan = c.check(INPUT / "requests.json", PLAN)
    tick, bind = t.begin(
        STAGE,
        t.R / "integration.py",
        t.R / "browser.py",
        t.S / "room.py",
        t.S / "placed.py",
        Path("ilm_client.py"),
        Path("tools/ilm-read"),
        Path(pdf.__file__).relative_to(Path.cwd()),
        *src.values(),
        plan,
        c.check(pdf.ARTICLE, pdf.PRINT),
    )
    client = api.Reader()
    cap = client.capabilities()
    assert cap["about"]["writer"]
    questions = json.loads(plan.read_bytes())["cases"][:6]
    results = {}
    exact = {}

    def record(tag, answer):
        results[tag] = certify(answer)
        print(tag, answer.stop, flush=True)
        return answer

    def call(*args, work):
        cp = subprocess.run(
            [str(EXECUTABLE), *map(str, args)],
            cwd=work,
            timeout=480,
            check=False,
            capture_output=True,
            text=True,
        )
        assert cp.returncode in (0, 3), cp.stderr[:250]
        return cp.stdout

    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        assert json.loads(call("--list", work=path))["modes"] == cap["about"]["modes"]
        q = questions[0]["question"]
        x = record("notice", client.ask(q, src["notice"], mode="discuss"))
        for i in (1, 2):
            record(f"notice-follow-{i}", client.follow(questions[i]["question"]))
        x.save(path / "file")
        assert certify(saved(path / "file")) == results["notice"]
        # Exercise the packaged executable from outside the checkout.
        cli = call(
            "--mode",
            "discuss",
            "--document",
            src["notice"].absolute(),
            q,
            "--follow",
            questions[1]["question"],
            "--out",
            "cli",
            work=path,
        )
        for row, tag in zip(
            map(json.loads, cli.splitlines()),
            ["notice", "notice-follow-1"],
            strict=True,
        ):
            a = record("cli-" + tag, saved(path / row["path"]))
            assert {k: row[k] for k in results[tag]["summary"]} == results[tag][
                "summary"
            ]
            for k in conversation.CORE:
                assert results[tag]["sha256"][k] == a.record["sha256"][k]

        packet = x.files["page.eqp"]
        ids = vocabulary().encode(q)
        for label, ink in [
            ("marks", x.files["question.eqg"]),
            ("ids", list(ids)),
            ("typed", q),
        ]:
            y = record(label, client.ask(ink, packet, mode="discuss"))
            assert x.record["page"]["rgb"] == y.record["page"]["rgb"]
            assert (
                x.record["question"]["fingerprint"]
                == y.record["question"]["fingerprint"]
            )
            assert y.glyphs == x.glyphs and y.picture == x.picture and y.stop == x.stop

        for i in range(3):
            item = questions[i + 3]
            y = record(
                f"changed-{i}",
                client.ask(item["question"], src["edit"], mode="discuss")
                if i == 0
                else client.follow(item["question"]),
            )
            assert y.record["page"]["rgb"] != x.record["page"]["rgb"]
            for name, key in [
                (f"changed-{i}", i + 3),
                ("notice" + (f"-follow-{i}" if i else ""), i),
            ]:
                a = results[name]["summary"]
                item = questions[key]
                exact[name] = browser.score(
                    a["text"], item["expected"], a["complete"], item["numeric"]
                )
        # Painted evidence and independent writing share a page and question.
        for label in ["extract", "guided", "wide"]:
            y = record(label, client.ask(q, src["notice"], mode=label))
            assert y.record["evidence"]["source"]["rgb"] == x.record["page"]["rgb"]
            assert not client.can_follow
        title, expected, number = pdf.QUESTIONS[0]
        y = record(
            "pdf-title", client.ask(title, pdf.ARTICLE, page=number, mode="discuss")
        )
        assert (
            y.record["citation"]["pdf"] == pdf.PRINT and y.summary()["page"] == number
        )
        exact["pdf-title"] = browser.score(y.text, expected, y.complete, False)
        # A generated strip is itself a question. Preserve any original unseen marks.
        y = record("reenter", client.ask(x.glyphs, mode="discuss"))
        assert y.record["question"]["fingerprint"] == x.record["answer"]["visible"]
    assert len(results) == 16
    t.issue(
        STAGE,
        tick,
        bind,
        results=results,
        transport=len(results),
        content=exact,
        scope="Repeated public sources and a user-authored correction. Application exercise only.",
    )


if __name__ == "__main__":
    main()
