"""Continue at request 11 after loss of the stdout pipe. No earlier address can be requested."""

import sys
import time
import re
import requests
from . import study as s, fetch
from .study import c

ROBOTS = "eda2bc852443f3f29d31eb04d37b26476654dc33b29256fb882819da23d189a5"
TENTH = "a4a2ffacc7400b1e42764383b575324dd7f2d04864257169149b84280a53d88b"
RESERVE = "52ff1e6226300ae4f7f60e457165df63f9ae941fadb5fb3faaa0501fda6017e8"


def main():
    t, b = s.begin(
        "downloads",
        s.R / "fetch.py",
        s.R / "remainder.py",
        c.check(s.path("reserve"), RESERVE),
    )
    assert int(c.cost(t)["memory.max"]) <= 1 << 30
    rows = s.read("reserve", RESERVE)["cases"]
    assert {q.name for q in s.W.glob("*.pdf")} == {
        r["arxiv"] + ".pdf" for r in rows[:10]
    }
    assert len(list(s.W.glob("call-*.json"))) == 9
    files = {"robots.txt": ROBOTS}
    robot = c.check(s.W / "robots.txt", ROBOTS)
    delay, policy = fetch.policy(robot.read_bytes())
    calls = []
    for i, rec in enumerate(rows[:10]):
        name = rec["arxiv"] + ".pdf"
        p = s.W / name
        if i < 9:
            h = s.W / f"call-{i:02d}.json"
            item = c.read(h)
            files[h.name] = c.sha(h)
            assert (
                item["file"] == name
                and item["size"] == p.stat().st_size
                and item["id"] == rec["id"]
                and item["outcome"] == 200
            )
            assert item["start"] >= (
                delay - 0.1 if not calls else calls[-1]["start"] + delay - 0.1
            )
        else:
            assert name == "2003.08385.pdf"
            c.check(p, TENTH)
            item = dict(
                id=rec["id"],
                file=name,
                size=p.stat().st_size,
                outcome="complete-pdf-no-terminal-timing",
                start=None,
                seconds=None,
            )
        assert (
            p.read_bytes().startswith(b"%PDF-") and b"%%EOF" in p.read_bytes()[-4096:]
        )
        files[name] = c.sha(p)
        calls.append(item)
    stopped = False
    with requests.Session() as client:
        client.headers["User-Agent"] = fetch.AGENT
        wait = start = time.monotonic()
        for i, row in enumerate(rows[10:], 10):
            addr = row["arxiv"]
            url = row["url"]
            assert (
                re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}", addr)
                and url == "https://arxiv.org/pdf/" + addr
            )
            entry = {"id": row["id"], "file": None, "continuation": True}
            if (
                stopped
                or not policy.can_fetch(fetch.AGENT, url)
                or time.monotonic() - start > 55 * 60
            ):
                entry.update(outcome="skipped")
            else:
                time.sleep(max(0, wait + delay - time.monotonic()))
                wait = time.monotonic()
                entry.update(start=wait - start)
                try:
                    status, buf = fetch.read(client, url, fetch.MAX_PDF)
                except requests.RequestException as exc:
                    status, buf = type(exc).__name__, b""
                if status in fetch.HALT or (
                    isinstance(status, str) and "Error" in status
                ):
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
                del buf
            calls.append(entry)
            key = f"call-{i:02d}.json"
            files[key] = c.save(s.W / key, entry)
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
        recovery=dict(
            previous_unit="run-u745694.service",
            unit_status=120,
            observer_status=143,
            preserved=10,
            previous_utc=["2026-12-30T05:03:10Z", "2026-12-30T05:08:22Z"],
            note="The previous output pipe closed. Request ten committed a complete file before losing its timing record. No PDF was requested twice. Start times refer to each run separately and CPU and peak costs cover only the continuation.",
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit(2)
    main()
