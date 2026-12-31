"""Use the standard-library command from a different directory against the running desk."""

from base64 import b64decode
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from PIL import Image
from research.reading_switch.live import pid
from . import study as s, tasks
from .study import c


def main(pin, owner):
    assert int(owner) == pid()
    t, b = s.begin("client", s.ROOT / "client.py", s.file("browser"), "tools/ilm-say")
    browser = s.read("browser", pin)
    metrics = s.read("check", browser["check"])
    result = s.read("result", metrics["result"])
    actor = result["provisional"]
    old = result["systems"][actor]
    thread = {x["name"]: x for x in old["threads"]}
    rows = []
    with TemporaryDirectory(dir=s.WORK) as tmp:
        root = Path(tmp).resolve()
        exe = Path.home() / ".local/bin/ilm-say"
        assert exe.resolve() == Path("tools/ilm-say").resolve()

        def one(label, reference, *args, stdin=None):
            base = root / label
            mark = perf_counter()
            proc = subprocess.run(
                [exe, "--out", base, *args],
                cwd=root,
                input=stdin,
                capture_output=True,
                text=True,
                timeout=150,
            )
            duration = perf_counter() - mark
            if proc.returncode:
                raise RuntimeError((label, proc.returncode, proc.stderr[-210:]))
            assert stat.S_IMODE(base.stat().st_mode) == 0o700
            for f in base.iterdir():
                assert f.stat().st_mode & 0o077 == 0
            r = dict(
                label=label,
                wall=duration,
                files={f.name: c.sha(f) for f in base.iterdir()},
            )
            data = (base / "text.txt").read_bytes().decode()
            if reference is not None:
                meta = json.loads((base / "result.json").read_bytes())
                v = meta["reading"]["reply"]
                assert (data, v["stop"]) == (reference["answer"], reference["stop"])
                assert (
                    v["text"] == data and v["answer"]["sha"] == r["files"]["answer.eqg"]
                )
                assert proc.stdout.rstrip() == data.rstrip()
                assert r["files"].get("answer.png") and r["files"].get(
                    "conversation.json"
                )
                turn = json.loads((base / "conversation.json").read_bytes())
                assert turn["history"][-1]["answer"] == data
                r.update(answer=data, model=meta["model"], stop=v["stop"])
            rows.append(r)
            print(label, round(duration, 2), flush=True)
            return base

        for group in (2, 7):
            name, _, parts = tasks.QA[group]
            a = thread[name]["turns"]
            prev = one(name + "-one", a[0], stdin=parts[0][0])
            one(
                name + "-two", a[1], "--resume", prev / "conversation.json", parts[1][0]
            )
        b1 = one(
            "print",
            None,
            "--mode",
            "glyphs",
            "--source",
            (s.PREVIOUS / "01-mixed/input.png").resolve(),
        )
        evidence = browser["screens"]["desktop"]["ink"]
        assert (
            c.sha(b1 / "proposed.eqg") == evidence["proposed"]
            and c.sha(b1 / "observed.eqg") == evidence["observed"]
        )
        a = next(
            rec
            for rec in browser["screens"]["desktop"]["answers"]
            if rec["key"] == "camera"
        )
        b2 = one(
            "line",
            a,
            "--mode",
            "lines",
            "--source",
            b1 / "proposed.eqg",
            "--question-file",
            (s.PREVIOUS / "01-mixed/question.eqg").resolve(),
        )
        assert c.sha(b2 / "answer.eqg") == a["stream"]["sha"]
        with Image.open(s.BASE / "poster.png") as im, Image.open(
            s.BASE / "library.png"
        ) as second:
            im.save(
                root / "two.pdf",
                resolution=144,
                quality=95,
                save_all=True,
                append_images=[second],
            )
        a = next(
            rec
            for rec in browser["screens"]["desktop"]["answers"]
            if rec["key"] == "pdf"
        )
        b3 = one("page", a, "--source", "two.pdf", "--page", "2", tasks.QA[11][2][0][0])
        assert c.sha(b3 / "answer.eqg") == a["stream"]["sha"]
        payload = (b3 / "conversation.json").read_bytes()
        doc = json.loads(payload)
        assert (
            doc["page"]["kind"] == "pixels"
            and b64decode(doc["page"]["data"])[:4] == b"\x89PNG"
        )
        failed = subprocess.run(
            [exe, "--out", b3, "Replace it."], capture_output=True, cwd=root
        )
        assert (
            failed.returncode == 1
            and payload == (b3 / "conversation.json").read_bytes()
        )
    assert int(owner) == pid() and len(rows) == 7
    s.end(
        "client",
        t,
        b,
        browser=pin,
        model=actor,
        calls=rows,
        existing_preserved=True,
        os=os.uname().sysname,
        matched=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
