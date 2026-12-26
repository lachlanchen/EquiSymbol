"""Open the installed --compiled service and compare the files received in two independent browser tabs."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
from selectors import DefaultSelector, EVENT_READ
import signal
import socket
from subprocess import PIPE, Popen, TimeoutExpired
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from playwright.sync_api import sync_playwright

from equisymbol import space_glyphs
from research.vision_paths import gpu_lock
from research.reading_edition.install import measure
from research.reading_edition.visit import Test
from research.sightline import checkout
from research.visual_values import install, study as vision, visit
from . import study as s
from .study import c

CMD = ["-m", "equisymbol.ilm_memory", "--serve", "--compiled", "--port", "0"]


@contextmanager
def service(tree, receipt):
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for key in ("PYTHONPATH", "EQUISYMBOL_ILM_ROOT"):
        env.pop(key, None)
    begin = perf_counter()
    with Popen([sys.executable, "-u", *CMD], cwd=tree, stdout=PIPE, env=env) as cli:
        try:
            port = None
            with DefaultSelector() as selector:
                selector.register(cli.stdout, EVENT_READ)
                b = b""
                while cli.poll() is None and perf_counter() - begin < 660:
                    if selector.select(timeout=4):
                        part = os.read(cli.stdout.fileno(), 4096)
                        if not part:
                            break
                        b = (b + part)[-8192:]
                        match = re.search(
                            rb"(?:^|\n)http://127\.0\.0\.1:([0-9]+)/\r?\n", b
                        )
                        if match:
                            port = int(match[1])
                            break
            if port is None:
                raise RuntimeError(f"Server was not ready, exit {cli.poll()}")
            receipt["startup_s"] = perf_counter() - begin
            yield SimpleNamespace(server_port=port)
        finally:
            if cli.poll() is None:
                cli.send_signal(signal.SIGINT)
                try:
                    cli.wait(timeout=75)
                except TimeoutExpired:
                    cli.kill()
                    cli.wait()
                    raise
    assert cli.returncode == 0
    with socket.socket() as sock:
        sock.settimeout(3)
        assert sock.connect_ex(("127.0.0.1", port)) != 0
    receipt["closed"] = True


class Client(Test):
    def ask(self, name, old, fresh=True, picture=False):
        if fresh:
            self.clear()
            self.option()
            self.p.locator("#arm").select_option(old["arm"])
            if picture:
                self.p.locator("#file").set_input_files(str(visit.SOURCE))
                self.p.locator("#paper").wait_for()
                self.wait()
        else:
            assert self.p.locator("#arm").input_value() == old["arm"]
            assert self.p.locator("#follow").is_checked()
        prompt = visit.PAGE if picture else visit.ASK if fresh else old["question"]
        self.p.locator("#query").fill(prompt)
        self.p.locator("#send").click()
        self.wait()
        self.p.locator(".output .line").last.wait_for()
        packet = self.download('.output a[download="answer.eqg"]', name + ".eqg")
        proof = self.download('.output a[download="answer.png"]', name + ".png")
        assert (
            c.digest(packet) == old["packet_sha256"]
            and c.digest(proof) == old["proof_sha256"]
        )
        self.p.locator(".output details").last.locator("summary").click()
        details = json.loads(
            self.download('.output a[download="trace.json"]', name + ".json")
        )
        trace = details["trace"]
        assert details["arm"] == old["arm"] == trace["arm"]
        assert trace["execution"] == ("ordinary" if old["arm"] == "line" else "shared")
        assert trace["reused"] == old["reused"]
        if old.get("size"):
            folder = self.folder / name
            folder.mkdir()
            for k in ("sheet.png", "cuts.json"):
                self.download('.output a[download="' + k + '"]', name + "/" + k)
            assert space_glyphs.unpack(folder) == packet
        self.snap(name)
        assert not self.errors
        print("matched", name, old["arm"], len(packet), flush=True)
        return dict(
            arm=old["arm"],
            execution=trace["execution"],
            reused=trace["reused"],
            packet=c.digest(packet),
            image=c.digest(proof),
            id=name,
            paragraph=bool(old.get("size")),
        )


def compare(host, folder, cases):
    with sync_playwright() as web:
        browser = web.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            a, b = (
                Client(
                    host,
                    browser.new_page(
                        viewport=dict(width=1290, height=1068),
                        locale="en-US",
                        accept_downloads=True,
                    ),
                    folder,
                )
                for _ in range(2)
            )
            rows = []
            for tab, key in [
                (a, "first"),
                (b, "level"),
                (a, "detail"),
                (b, "level-next"),
                (a, "detail-next"),
                (b, "line"),
                (a, "detail-photo"),
                (b, "level-photo"),
                (a, "first"),
            ]:
                if key not in cases:
                    assert (
                        key.endswith("-next") and not cases[key.split("-")[0]]["follow"]
                    )
                    continue
                rows.append(
                    tab.ask(
                        f"{len(rows)}-{key}",
                        cases[key],
                        not key.endswith("-next"),
                        key.endswith("-photo"),
                    )
                )
            return rows
        finally:
            browser.close()


def main(pin):
    t = s.begin("server", True)
    os.umask(0o077)
    score = s.read("result", pin)
    assert score["verified"]
    audit = s.read("measured", score["measured"])
    release = vision.read("browser", audit["browser"])
    cases = release["browser"]["cases"]
    path = s.W / "install"
    if path.exists():
        raise FileExistsError(path)
    steps = {}
    report = {}
    inputs = s.bind(
        s.path("result"),
        s.path("measured"),
        vision.path("browser"),
        s.R / "server.py",
        vision.R / "install.py",
        "research/reading_edition/visit.py",
        "research/reading_edition/install.py",
        visit.SOURCE,
    )
    with gpu_lock().open("a+") as lock, TemporaryDirectory(dir=s.W) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root = Path(tmp).resolve()
        tree = root / "kit"
        folder = root / "files"
        folder.mkdir()
        bundle, pins = install.sparse(tree)
        assert all(release["bindings"][k] == v for k, v in pins.items())
        assert bundle["count"] == release["installation"]["count"]
        inputs |= pins
        with measure(steps, "setup"):
            assert (
                checkout.run(tree, "equisymbol.setup_sightline")["result"]["alphabet"]
                == "linked"
            )
        try:
            with measure(steps, "server"), service(tree, report) as host:
                rows = compare(host, folder, cases)
            c.verify(inputs)
            assert rows[0]["packet"] == rows[-1]["packet"]
        except BaseException:
            folder.rename(s.W / ("server-interrupted-" + os.environ["INVOCATION_ID"]))
            raise
        folder.rename(path)
    files = {
        str(x.relative_to(path)): c.sha(x)
        for x in sorted(path.rglob("*"))
        if x.is_file()
    }
    s.publish(
        "server",
        t,
        inputs,
        result=pin,
        install=bundle,
        command=CMD,
        rows=rows,
        files=files,
        intervals=steps,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
