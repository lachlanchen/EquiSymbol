"""Read question titles only. Cache a single private, attributed projection per page."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time, time, sleep
import json
import os
import requests

REL = Path("page-encoder/writing/library/photographs/lines/context/boundaries")
PUBLIC = Path("evidence/stream-v1") / REL
PRIVATE = Path(".local/stream-v1") / REL
PAGES = PRIVATE / "titles"
PLAN = PUBLIC / "source.md"
PLAN_SHA = "c25064a1785bb00f3d31afe0bc59f958559b4a1ea2b3c2b882e51dbcb6d987a3"
SOURCES = PUBLIC / "requests.json"
SEARCH = (
    ("chinese", "etymology", 12),
    ("english", "etymology", 12),
    ("chinese", "characters", 12),
    ("english", "meaning", 12),
    ("chinese", None, 25),  # Anonymous API ceiling, https://api.stackexchange.com/docs
)
URL = "https://api.stackexchange.com/2.3/questions"
LAST = 1796083199


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    with path.open("x") as out:
        json.dump(data, out, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        out.write("\n")


def address(site, tag, i):
    return dict(
        site=site,
        pagesize=100,
        page=i,
        order="desc",
        sort="creation",
        todate=LAST,
        **({"tagged": tag} if tag else {}),
    )


def subset(item):
    return {
        k: item.get(k)
        for k in ["title", "link", "question_id", "creation_date", "last_edit_date", "content_license"]
    } | {"author": {k: item.get("owner", {}).get(k) for k in ("display_name", "link")}}


def get_page(session, query):
    result = session.get(URL, params=query, timeout=(8, 22))
    result.raise_for_status()
    response = result.json()
    items = [subset(post) for post in response["items"]]
    assert all(
        0 < el["creation_date"] <= LAST
        and el["link"].startswith("https://" + query["site"] + ".stackexchange.com/")
        for el in items
    )
    assert len(items) <= query["pagesize"]
    return dict(
        query=query,
        data=items,
        metadata=dict(
            received=int(time()),
            url=result.url,
            content=sha256(result.content).hexdigest(),
            size=len(items),
            more=response["has_more"],
            left=response["quota_remaining"],
            backoff=response.get("backoff", 0),
        ),
    )


def collect(session):
    roster = {}
    for site, tag, limit in SEARCH:
        for j in range(1, limit + 1):
            p = PAGES / f"{site}-{tag or 'all'}-{j:02d}.json"
            query = address(site, tag, j)
            if not p.exists():
                ans = get_page(session, query)
                save(p, ans)
                sleep(max(0.55, float(ans["metadata"]["backoff"]) + 0.1))
            ans = json.loads(p.read_bytes())
            cfg = ans["metadata"]
            assert ans["query"] == query and cfg["size"] == len(ans["data"])
            roster[p.name] = dict(**cfg, saved=digest(p))
            if cfg["left"] < 10:
                raise RuntimeError("Quota low. Keep all received pages.")
            if not cfg["more"]:
                break
        print(site, tag, j, cfg["left"], flush=True)
    return roster


def main():
    t = perf_counter()
    assert __debug__ and digest(PLAN) == PLAN_SHA and not SOURCES.exists()
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    quota, period = map(int, (cg / "cpu.max").read_text().split())
    assert quota <= period and int((cg / "memory.max").read_text()) <= 5 * 2**30
    assert (cg / "memory.swap.max").read_text().strip() == "0"
    os.umask(0o077)
    PAGES.mkdir(parents=True, exist_ok=True)
    with requests.Session() as s:
        s.headers.update(
            {
                "User-Agent": "EquiSymbol-ILM/0.7 (visual span study; https://github.com/lachlanchen/EquiSymbol)"
            }
        )
        pages = collect(s)
    cost = dict(
        seconds=perf_counter() - t,
        cpu_seconds=process_time(),
        cpu=1,
        peak_bytes=int((cg / "memory.peak").read_text()),
        swap_bytes=int((cg / "memory.swap.peak").read_text()),
    )
    assert not cost["swap_bytes"] and cost["seconds"] < 1800
    os.umask(0o022)
    save(SOURCES, dict(source=PLAN_SHA, implementation=digest(__file__), responses=pages, cost=cost))
    print(digest(SOURCES), cost, flush=True)


if __name__ == "__main__":
    main()
