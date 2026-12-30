"""Use the fixed one-request per document implementation on these new addresses."""

from __future__ import annotations
import re
import sys
import time
import requests
from research.paper_on_desk.fetch import AGENT, MAX_PDF, ROBOTS, HALT, policy, read
from . import study as s
from .study import c


def main(pin):
    assert pin == "c829c7a7db3a1c42039d491143a04d06c1409380f62646e44cc9934157605f22"
    t, b = s.begin(
        "downloads",
        "research/paper_on_desk/fetch.py",
        s.R / "fetch.py",
        c.check(s.path("reserve"), pin),
    )
    assert int(c.cost(t)["memory.max"]) <= 1 << 30
    rows = s.read("reserve", pin)["cases"]
    assert len(rows) == 56 and [r["ordinal"] for r in rows] == list(range(88, 144))
    assert len(set(r["arxiv"] for r in rows)) == 56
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
