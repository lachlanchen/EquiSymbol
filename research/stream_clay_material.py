"""Source-only extension for photographic admission. All image bytes stay local."""

from collections import Counter
from hashlib import sha256
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from research.stream_tablets import opened, URL, NAME, MAX_BYTES, photo
from research.stream_clay_order import files, extract, PIN, verified, CARD, SOURCES, bind
from research.stream_legend import ROOT, EVIDENCE, sha, write
from research.emit_stream_inline import cpu, receipt

LOCAL = ROOT / "clay/material"
PUBLIC = EVIDENCE / "clay/material"
PLAN = "f5c7a6a6db4168112f4feba09d3e2b8446e8e26e8711e3b6aa47307d114dd630"
PRIOR = "ae1d20dbe6ef5268a14ee01a1d5cccc9af494d309e10f95dee63bbdd5e8d00d5"
DATA = PUBLIC / "photos.json"
ROSTER = LOCAL / "roster.json"


def digest(x):
    return sha256(x).hexdigest()


def candidates():
    if sha(PUBLIC / "plan.md") != PLAN:
        raise ValueError("plan")
    signed = verified(CARD, PRIOR)
    if bind() != signed["bindings"]:
        raise ValueError("changed files")
    past = verified(SOURCES, PIN)["tablets"]
    images = {row["pixel"] for row in past}
    groups, _ = extract(files(), {row["name"] for row in past})
    counts = Counter()
    for address, line in groups.items():
        for value in line.values():
            if value[0] > 0:
                counts[address[0]] += 1
    rank = sorted(
        (name for name, n in counts.items() if n >= 30 and NAME.fullmatch(name)),
        key=lambda s: digest(("material/1/" + s).encode()),
    )
    return rank, images


def fetch():
    started = time.perf_counter()
    cg = cpu()
    if ROSTER.exists() or DATA.exists():
        raise FileExistsError(DATA)
    roster, past = candidates()
    LOCAL.mkdir(parents=True, exist_ok=True)
    status = Counter()
    records = []
    previous = 0.0
    for name in roster[:160]:
        f = photo(name)
        url = URL.format(name)
        try:
            if not f.exists():
                interval = time.monotonic() - previous
                if interval < 1.1:
                    time.sleep(1.1 - interval)
                req = Request(
                    url,
                    headers={
                        "User-Agent": "EquiSymbol/1.0 (noncommercial glyph localization research; github.com/lachlanchen/EquiSymbol)"
                    },
                )
                previous = time.monotonic()
                with urlopen(req, timeout=20) as response:
                    data = response.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    raise ValueError("large object")
                image = opened(data)
                f.with_suffix(".download").write_bytes(data)
                f.with_suffix(".download").replace(f)
            else:
                data = f.read_bytes()
                image = opened(data)
            key = digest(image.tobytes())
            if key in past:
                status["duplicate"] += 1
                continue
            past.add(key)
            records.append(
                dict(name=name, file=digest(data), image=key, size=image.size, bytes=len(data))
            )
            status["photograph"] += 1
            if len(records) % 4 == 0:
                print("available", len(records), sum(status.values()), flush=True)
            if len(records) == 32:
                break
        except HTTPError as ex:
            status[str(ex.code)] += 1
            if ex.code in (401, 403, 429):
                break
        except (ValueError, OSError) as ex:
            status[type(ex).__name__] += 1
    write(ROSTER, records)
    write(
        DATA,
        dict(
            code=sha(__file__),
            plan=PLAN,
            before=PIN,
            list_source=PRIOR,
            eligible=len(roster),
            outcomes=dict(status),
            selected=len(records),
            order=digest(("\n".join(roster)).encode()),
            roster=sha(ROSTER),
            bytes=sum(r["bytes"] for r in records),
            cost=receipt(cg, started),
        ),
    )
    print(sha(DATA), len(records), status, flush=True)


def fresh(pin):
    data = verified(DATA, pin)
    if data["code"] != sha(__file__) or data["plan"] != PLAN:
        raise ValueError("changed preparation")
    entries = verified(ROSTER, data["roster"])
    for r in entries:
        raw = photo(r["name"]).read_bytes()
        im = opened(raw)
        if digest(raw) != r["file"] or digest(im.tobytes()) != r["image"]:
            raise ValueError("changed original")
        yield r["name"], im


if __name__ == "__main__":
    fetch()
