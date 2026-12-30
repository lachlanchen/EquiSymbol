"""Fetch individual registered addresses once each. Never follow links or render the PDF."""

from __future__ import annotations
import re
import sys
import time
from urllib.robotparser import RobotFileParser
import requests
from . import study as s
from .study import c

MAX_PDF = 32 << 20
AGENT = "EquiSymbolResearch/1.0 (+https://github.com/lachlanchen/EquiSymbol)"
ROBOTS = "https://arxiv.org/robots.txt"
HALT = (401, 403, 407, 429, 451, 503)


def policy(raw):
    rules = RobotFileParser(ROBOTS)
    rules.parse(raw.decode("utf-8").splitlines())
    delay = rules.crawl_delay(AGENT)
    if delay is None:
        raise ValueError("A published crawl delay is required")
    return max(delay, 30) + 1, rules


def read(sess, url, limit):
    start = time.monotonic()
    with sess.get(
        url, timeout=(18, 30), stream=True, allow_redirects=False
    ) as response:
        status = response.status_code
        if status != 200:
            return status, b""
        parts = []
        for p in response.iter_content(65536):
            if time.monotonic() - start > 60 or len(parts) * 65536 + len(p) > limit:
                return "limit", b""
            parts.append(p)
        return status, b"".join(parts)


def main(pin):
    t, b = s.begin("downloads", s.R / "fetch.py", c.check(s.path("reserve"), pin))
    assert int(c.cost(t)["memory.max"]) <= 1 << 30
    rows = s.read("reserve", pin)["cases"]
    calls = []
    files = {}
    assert not (s.W / "robots.txt").exists()
    with requests.Session() as session:
        session.headers["User-Agent"] = AGENT
        start = time.monotonic()
        status, raw = read(session, ROBOTS, 1 << 20)
        if status != 200:
            raise ValueError("No server access instructions")
        delay, rules = policy(raw)
        files["robots.txt"] = c.install(s.W / "robots.txt", lambda out: out.write(raw))
        wait = start
        stopped = False
        for i, row in enumerate(rows):
            addr = row["arxiv"]
            url = row["url"]
            assert (
                re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}", addr)
                and url == "https://arxiv.org/pdf/" + addr
            )
            entry = {"id": row["id"], "file": None}
            if (
                stopped
                or not rules.can_fetch(AGENT, url)
                or time.monotonic() - start > 64 * 60
            ):
                entry.update(outcome="skipped")
            else:
                time.sleep(max(0, wait + delay - time.monotonic()))
                wait = time.monotonic()
                entry.update(start=wait - start)
                try:
                    status, buf = read(session, url, MAX_PDF)
                except requests.RequestException as exc:
                    status, buf = type(exc).__name__, b""
                if status in HALT or (isinstance(status, str) and "Error" in status):
                    stopped = True
                if (
                    status == 200
                    and buf.startswith(b"%PDF-")
                    and b"%%EOF" in buf[-4096:]
                ):
                    name = addr + ".pdf"
                    files[name] = c.install(s.W / name, lambda out: out.write(buf))
                    entry.update(file=name, size=len(buf))
                entry.update(outcome=status, seconds=time.monotonic() - wait)
                print(i, row["split"], status, entry.get("size", 0), flush=True)
                del buf
            calls.append(entry)
            c.save(s.W / f"call-{i:02d}.json", entry)
    for name in files:
        c.check(s.W / name, files[name])
    s.finish(
        "downloads",
        t,
        b,
        delay_s=delay,
        files=files,
        calls=calls,
        readable_by_header=sum(bool(x["file"]) for x in calls),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
