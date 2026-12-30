"""Find evidence without passing any typeset letters to a model."""

from collections import defaultdict, Counter
from functools import lru_cache
from hashlib import sha256
import orjson

from research.paper_on_desk import mapping as geo
from research.scientific_reading import grade as original
from .study import c

N = 12


def phrases(value):
    for i in range(len(value) - N + 1):
        yield i, value[i : i + N]


class Mapper:
    def __init__(self, planes):
        self.planes = planes
        self.index = {}
        for plane in planes:
            for i, piece in phrases(plane.normalized):
                self.index[piece] = None if piece in self.index else (plane.number, i)

    def tolerant(self, value):
        text = geo.reduce_text(value)
        n = len(text)
        start = dict(phrase=c.digest(value), length=n)
        if n < 20:
            return start | dict(status="short")
        count = Counter(v for _, v in phrases(text))
        pages = defaultdict(lambda: defaultdict(set))
        for i, v in phrases(text):
            addr = self.index.get(v)
            if count[v] != 1 or addr is None:
                continue
            page, where = addr
            page_map = pages[page]
            for j in range(N):
                page_map[i + j].add(where + j)
        chosen = [
            k for k, p in pages.items() if len(p) >= 20 and 100 * len(p) >= 65 * n
        ]
        if not chosen:
            return start | dict(status="absent")
        if len(chosen) > 1:
            return start | dict(status="ambiguous")
        page = chosen[0]
        table = pages[page]
        plane = self.planes[page - 1]
        assert plane.number == page
        at = []
        for i, cell in sorted(table.items()):
            if len(cell) != 1:
                continue
            where = next(iter(cell))
            center = plane.centers[where]
            assert text[i] == plane.normalized[where]
            if center is not None:
                at.append(center)
        ok = len(at) >= 18 and 100 * len(at) >= 60 * n
        return start | dict(
            status="located" if ok else "coordinates",
            page=page,
            coverage=len(table),
            points=at,
        )

    @lru_cache(maxsize=4096)
    def trace(self, text, mode):
        if text.startswith("FLOAT SELECTED"):
            return dict(phrase=c.digest(text), status="figure")
        if mode == "strict":
            return geo.locate(text, self.planes)
        if mode != "anchor":
            raise ValueError(mode)
        return self.tolerant(text)

    def annotation(self, answer, mode, regions):
        ref = original.reference(answer, {})
        raw = [self.trace(v, mode) for v in answer["answer"]["evidence"] if v]
        pages = {t["page"] for t in raw if t["status"] == "located"}
        sites = set()
        records = []
        for t in raw:
            rec = t.copy()
            matches = geo.supported(t, regions)
            if "points" in rec:
                points = rec.pop("points")
                rec.update(
                    mapped=len(points),
                    position_digest=sha256(orjson.dumps(points)).hexdigest(),
                )
            rec.update(sites=matches)
            sites.update(matches)
            records.append(rec)
        ref.update(pages=sorted(pages), sites=sorted(sites), audit=records)
        return ref

    def close(self):
        self.trace.cache_clear()
