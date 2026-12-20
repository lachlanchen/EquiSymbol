"""Exercise the installed directory from empty folders with no development import path."""

from __future__ import annotations
import json
import os
from pathlib import Path
import socket
import subprocess
import signal
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from contextlib import contextmanager

from research.inline_glyphs import visit
from research.sight import examples
from research.visual_dialogue import common as c, interact, responses
from equisymbol.visual_dialogue import volume, characters, exchange
from . import install, start

E = c.BASE / "reader-kit"
W = c.HOME / "reader-kit"


class Tab(interact.Browser):
    def click(self, key):
        # Chromium need not retain a no-store stream for Network.getResponseBody.
        # Read one clone of the real POST response. The UI gets the unmodified
        # response and consumes its own stream. Never send the request twice.
        self.page.evaluate(
            """op=>{
            const original=window.fetch;
            window.fetch=async function(...args) {
                const [url,options]=args;
                const response=await original.apply(this,args);
                if(url==='/turn' && options?.body && JSON.parse(options.body).op===op) {
                    window.fetch=original;
                    window.measuredStream=response.clone().text();
                }
                return response;
            };
            delete window.measuredStream;
        }""",
            key,
        )
        wall = perf_counter()
        with self.page.expect_response(
            lambda r: r.url == self.base + "turn"
            and r.request.post_data_json["op"] == key
        ) as wait:
            self.tap(key)
        res = wait.value
        body = self.page.evaluate(
            "async()=>{ const s=await window.measuredStream;delete window.measuredStream;return s }"
        )
        events = [json.loads(line) for line in body.splitlines()]
        assert res.status == 200 and events[-1]["event"] == "done"
        return events, perf_counter() - wall, res.request.post_data_json


def verify_cli(folder, source, question, writer):
    rec = json.loads((folder / "reply.json").read_bytes())
    files = {
        str(p.relative_to(folder)): p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file() and p.name != "reply.json"
    }
    assert {k: c.digest(v) for k, v in files.items()} == rec["files"]
    assert (
        rec["model"]["model"] == writer
        and not rec["reused"]
        and not rec["follow"]
        and not rec["edited"]
    )
    interact.verify_picture(rec, files, "page", source)
    interact.verify_picture(rec, files, "question", question)
    packets = {
        c.digest(files[k + ".eqg"]) + ".eqg": files[k + ".eqg"]
        for k in ("marks", "answer")
    }

    class Streams:
        def read(self, k):
            return packets[k]

    d = rec["files"]
    seen = set()
    reply = responses.replay(
        Streams(),
        dict(
            record=rec["answer"],
            limit=192,
            marks=d["marks.eqg"],
            packet=d["answer.eqg"],
        ),
        seen,
    )
    assert files["answer.png"] == exchange.preview(reply.displayed.ink)
    assert files["marks.png"] == exchange.preview(reply.raw) and len(seen) == len(
        packets
    )
    return dict(
        ink=reply.displayed.ink.fingerprint,
        stop=reply.stop,
        text=reply.text,
        closed=reply.complete,
        timing=rec["timing"],
        files=d,
    )


def run_time(stderr):
    peaks = [
        int(line.split()[1])
        for line in stderr.splitlines()
        if line.startswith("max_allocated ")
    ]
    assert len(peaks) == 1 and 0 < peaks[0] <= 19 << 30
    return peaks[0]


def quiet(home, pin, work, cmd, *, server=False):
    assert not list(work.iterdir())
    env = {
        **os.environ,
        "PYTHONPATH": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    env.pop("PYTHONNOUSERSITE", None)
    env.pop("EQUISYMBOL_ILM_ROOT", None)
    args = [sys.executable, "-B", "-u", str(home), "--meter", "--pin", pin, *cmd]
    if server:
        return subprocess.Popen(
            args,
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    p = subprocess.run(
        args, cwd=work, env=env, capture_output=True, text=True, timeout=600
    )
    if p.returncode:
        raise ValueError(p.stderr[-1200:])
    return p


def cli(home, pin, work, writer):
    page = home / "equisymbol/sight_ui/examples"

    def path(f):
        return os.path.relpath(page / f, work)

    wall = perf_counter()
    r = quiet(
        home,
        pin,
        work,
        [
            "answer",
            "--device",
            "0",
            "--page-image",
            path("train-page-0.png"),
            "--question-image",
            path("train-question-0.jpg"),
            "--out",
            "received",
        ],
    )
    wall = perf_counter() - wall
    source, question, _, target = examples.sources("train", 0, 0)
    outcome = verify_cli(work / "received", source, question, writer)
    emitted = json.loads(r.stdout.splitlines()[-1])
    assert (emitted["stop"], emitted["answer"]) == (outcome["stop"], outcome["text"])
    return dict(
        **outcome,
        exact=outcome["closed"] and target == outcome["text"],
        wall_s=wall,
        allocated=run_time(r.stderr),
    )


@contextmanager
def running(home, pin, work, report):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    wall = perf_counter()
    child = quiet(
        home, pin, work, ["serve", "--device", "0", "--port", str(port)], server=True
    )
    lines = []
    try:
        for line in child.stdout:
            lines.append(line)
            if line.startswith(f"http://127.0.0.1:{port}/"):
                break
        else:
            raise RuntimeError("".join(lines)[-1100:])
        report.update(ready_s=perf_counter() - wall)
        yield port
    finally:
        if child.poll() is None:
            child.send_signal(signal.SIGINT)
        try:
            output, _ = child.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            raise
    if child.returncode:
        raise ValueError(output[-1200:])
    report.update(allocated=run_time(output), wall_s=perf_counter() - wall)


def exercise(home, pin, files, edition, comparison):
    from playwright.sync_api import sync_playwright

    report = {}
    with TemporaryDirectory() as work, running(
        home, pin, Path(work), report
    ) as port, sync_playwright() as engine:
        browser = engine.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            tab = Tab(browser, port, files, [])
            tab.visit("train", "zh")
            steps = []
            for i, (version, index) in enumerate([(0, 0), (1, 0), (1, 1)]):
                if i:
                    tab.tap("flip" if i == 1 else "otherQ")
                source, question, _, target = examples.sources("train", version, index)
                name = f"rail-{i}"
                row, assets = tab.submit(name, source, question)
                tab.capture(name)
                item = dict(
                    **row,
                    exact=row["closed"] and row["text"] == target,
                    **{
                        k: c.digest(assets[k])
                        for k in ("marks.eqg", "answer.eqg", "answer.png")
                    },
                )
                if not index:
                    old = comparison[0 if version == 0 else 3]
                    keys = (
                        "ink",
                        "text",
                        "stop",
                        "page",
                        "question",
                        "marks.eqg",
                        "answer.eqg",
                        "answer.png",
                    )
                    item["same"] = {k: item[k] == old[k] for k in keys}
                steps.append(item)
            report["answers"] = steps
            actual = characters.Characters.open(volume.library(), edition["characters"])
            try:
                mixed = visit.read(tab, actual, *visit.CASES[0])
                report["book"] = mixed
            finally:
                actual.close()
            assert not tab.errors
            report["files"] = tab.files
        finally:
            browser.close()
    return report


def run(protocol, release, choice, history):
    start_time = c.start()
    if (W / "release").exists() or (E / "deployment.json").exists():
        raise FileExistsError(W)
    bindings = {
        str(install.COMBINED): release,
        str(E / "protocol.md"): protocol,
        str(c.BASE / "answer-choice/result.json"): choice,
        str(c.BASE / "script-history/browser.json"): history,
        **c.pins(
            [
                install.C / "verify.py",
                install.C / "start.py",
                install.C / "install.py",
                c.R / "interact.py",
                c.R / "responses.py",
                Path(visit.__file__).resolve().relative_to(install.ROOT),
                Path(examples.__file__).resolve().relative_to(install.ROOT),
            ]
        ),
    }
    c.verify(bindings)
    examples.reproduce()
    combined = c.read(install.COMBINED, release)
    W.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=W) as temp:
        private = Path(temp).resolve() / "release"
        home = private / "box"
        begin = perf_counter()
        pin, book = install.install(
            home, release, library=True, choice=choice, history=history
        )
        install_time = perf_counter() - begin
        with TemporaryDirectory() as here:
            probe = quiet(home, pin, Path(here), ["check"])
            check = json.loads(probe.stdout)
            assert check["sha256"] == pin and check["total"] == sum(
                book["bytes"].values()
            )
        with TemporaryDirectory() as here:
            output = cli(home, pin, Path(here), book["edition"]["writer"])
            import shutil

            shutil.move(Path(here) / "received", private / "example")
        pictures = private / "browser"
        pictures.mkdir()
        response = exercise(home, pin, pictures, book["edition"], combined["rail"])
        first = response["answers"][0]
        equal = {k: first[k] == output[k] for k in ("text", "ink", "stop", "closed")}
        for k in ("marks.eqg", "answer.eqg", "answer.png"):
            equal[k] = first[k] == output["files"][k]
        assert start.verify(home, pin) == book
        c.verify(bindings)
        private.rename(W / "release")
    result = dict(
        bindings=bindings,
        inventory=pin,
        reader=release,
        bytes=book["bytes"],
        edition=book["edition"],
        packages=book["packages"],
        fonts=len(book["fonts"]),
        library=book["opencv"],
        install_s=install_time,
        files=len(book["files"]),
        command=output,
        web=response,
        equal=equal,
        cost=c.cost(start_time),
    )
    print("ready", c.save(E / "deployment.json", result), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
