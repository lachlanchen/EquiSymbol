"""Reconstruct every photograph, request, visible answer and spatial prediction."""

from collections import Counter, defaultdict
import sys
from zipfile import ZipFile
import numpy as np
from PIL import Image

from equisymbol.visual_dialogue import answer_region as r, ink, reading
from research.ink_prediction import sources
from research.visual_dialogue import common as c, responses
from . import source, study as s, emit, fetch


def unpack(info, hw):
    n = int(np.prod(hw))
    b = bytes.fromhex(info["mask"])
    if len(b) != (n + 7) // 8:
        raise ValueError("Unexpected mask length")
    cells = np.unpackbits(np.frombuffer(b, dtype=np.uint8))
    if cells[n:].any() or int(cells.sum()) != info["selected"]:
        raise ValueError("Invalid site record")
    return cells[:n].astype(bool).reshape(hw)


def full(grid, size):
    width, height = size

    # Use sorted boundaries between neighbouring sites. Exact equality goes right.
    def to(n, m):
        return np.searchsorted(
            np.arange(1, m) * 2 * n, (1 + 2 * np.arange(n)) * m, side="right"
        )

    return grid[to(height, grid.shape[0])[:, None], to(width, grid.shape[1])[None, :]]


def maps(obs, hw, params):
    h, w = hw
    u, v = obs.astype(float)
    x, y = np.meshgrid(
        np.linspace(-1 + 1 / w, 1 - 1 / w, w), np.linspace(-1 + 1 / h, 1 - 1 / h, h)
    )
    zero = np.zeros(hw)
    kernel = np.lib.stride_tricks.sliding_window_view
    counts = kernel(np.pad(np.ones(hw), 1), (3, 3)).sum((-2, -1))

    def value(which):
        k = params[which]
        bias, kx, ky, kxx, kyy = k[:5]
        base = zero + bias + kx * x + ky * y + kxx * x**2 + kyy * y**2
        if which == "position":
            return base
        a, b = k[5:].reshape(2, -1)
        if which in ("paired", "independent"):
            # Factor the two measured slices directly instead of building v-u.
            signal = np.einsum("ij,j->i", u, a - b) + np.einsum("ij,j->i", v, b)
            return base + signal.reshape(hw)
        select = u if which == "before" else v
        pos = np.einsum("ij,j->i", select, a + b).reshape(hw)
        surround = np.einsum("ij,j->i", select, b).reshape(hw)
        local = kernel(np.pad(surround, 1), (3, 3)).sum((-2, -1)) / counts
        return base + pos - local

    fields = np.stack([value(which) for which in (*r.ARMS, "paired")])
    gains = np.array([0.375, 0.375, 0.375, 0.375, 0, 0])[:, None, None]
    m = np.tanh(fields / 2)
    for _ in range(96):
        z = np.pad(m, ((0, 0), (1, 1), (1, 1)))
        neighbours = z[:, 1:-1, :-2] + z[:, 1:-1, 2:] + z[:, :-2, 1:-1] + z[:, 2:, 1:-1]
        m = np.tanh((fields + gains * neighbours) * 0.5)
    return dict(zip(emit.ARMS, (m + 1) * 0.5, strict=True))


def check_maps(obs, hw, size, pred, coeff):
    if set(pred) != set(emit.ARMS) or not np.isfinite(obs).all():
        raise ValueError("Incomplete hypotheses")
    check = maps(obs, hw, coeff)
    result = {}
    for k, prob in check.items():
        rec = pred[k]
        bitmap = unpack(rec, hw)
        if not np.array_equal(prob >= 0.5, bitmap):
            raise ValueError("Independent reconstruction disagrees on foreground")
        pixel = full(bitmap, size)
        if (
            c.digest(pixel.tobytes()) != rec["pixel"]
            or float(pixel.mean()) != rec["fraction"]
            or not 0 <= rec["uncertain"] <= bitmap.size
            or not 0 <= rec["residual"] <= 1.0e-8
            or not 0 < rec["rounding"] < 1.0e-8
        ):
            raise ValueError("Reconstructed mask disagrees")
        result[k] = bitmap
    return result


def correct_request(src, chosen, frame, page, question, proc, view):
    overlap = None
    photo = page
    if view in ("erased", "translated"):
        y, x = np.nonzero(frame)
        if view == "translated":
            y = (y + page.height // 2) % page.height
            x = (x + page.width // 2) % page.width
        mask = np.zeros(frame.shape, dtype=bool)
        mask[y, x] = True
        overlap = int(np.logical_and(mask, frame).sum())
        photo = Image.fromarray(
            np.where(mask[:, :, None], 127, np.asarray(page)).astype(np.uint8)
        )
    q = reading.take(question + "\nAnswer the question using a single word or phrase.")
    expected = r.request(proc, photo, q, typed=(view == "typed"))
    if (
        chosen["rgb"] != ink.visual_hash(photo)
        or chosen["camera"] != emit.camera(expected)
        or chosen["overlap"] != overlap
    ):
        raise ValueError("Reconstructed camera or intervention differs")
    if src["rgb"] != ink.visual_hash(page):
        raise ValueError("Wrong source")


def archive(pin):
    closed = s.read("emit", pin)
    parts = closed["parts"]
    if [v["first"] for v in parts] != list(range(0, s.VALID, emit.PART)):
        raise ValueError("Missing sections")
    if (
        closed["photos"] != s.VALID
        or closed["calls"] != s.VALID * 3 + s.SUBSET * 3
        or sum(v["calls"] for v in parts) != closed["calls"]
    ):
        raise ValueError("Incomplete call ledger")
    for part in parts:
        label = emit.name(part["first"])
        expected = {label + kind for kind in (".zip", ".bin", ".jsonl.gz")}
        if (
            set(part["files"]) != expected
            or part["fit"] != closed["fit"]
            or part["code"] != c.sha(emit.__file__)
        ):
            raise ValueError("Inconsistent output block")
        s.verify(part["files"])
    return closed


def content(closed):
    seen = 0
    for part in closed["parts"]:
        k = emit.name(part["first"]) + ".jsonl.gz"
        items = list(c.consume(s.W / k, part["files"][k]))
        if len(items) != part["photos"]:
            raise ValueError("Missing rows")
        for row in items:
            if row["ordinal"] != seen:
                raise ValueError("Incorrect order")
            seen += 1
            yield row
    if seen != s.VALID:
        raise ValueError("Wrong number of views")


def compare(a, b):
    n = max(len(a), len(b))
    total = sum(x == y for x, y in zip(a, b))
    return Counter(requests=1, same=int(a == b), decisions=n, equal=total)


def main(pin):
    start = s.start("seal")
    closed = archive(pin)
    trained = s.read("fit", closed["fit"])
    weights = r.coefficients(c.check(s.WEIGHT, trained["weights"]))
    if closed["source"] != trained["source"]:
        raise ValueError("Wrong training cohort")
    original, _, rows = source.sources(closed["source"])
    source.edition(original["edition"], ["val", "annotations"])
    validated = source.project("val")
    if any(not a.items() <= b.items() for a, b in zip(validated, rows, strict=True)):
        raise ValueError("Source records differ")
    bound = s.bind(
        "seal",
        s.path("emit"),
        s.path("source"),
        s.path("fit"),
        s.R / "source.py",
        s.R / "emit.py",
        s.WEIGHT,
        c.R / "responses.py",
        sources.s.R / "sources.py",
    )
    proc, _ = sources.processor()
    timing = defaultdict(list)
    diagnostics = Counter()
    peak = defaultdict(float)
    allrows = iter(content(closed))
    with ZipFile(fetch.archive("val")) as photos:
        for part in closed["parts"]:
            label = emit.name(part["first"])
            seen = set()
            with (s.W / (label + ".bin")).open("rb") as blob, ZipFile(
                s.W / (label + ".zip")
            ) as z:
                for _ in range(part["photos"]):
                    item = next(allrows)
                    i = item["ordinal"]
                    src = rows[i]
                    photo = source.photo(photos, src)
                    hw = tuple(src["grid"])
                    if any(src[k] != item[k] for k in ("print", "rgb", "grid")) or set(
                        item["views"]
                    ) != set(emit.sequence(src)):
                        raise ValueError("Changed input order or missing outputs")
                    selected = initial = before = None
                    for mode in emit.sequence(src):
                        row = item["views"][mode]
                        j = src["donor"] if mode == "exchanged" else i
                        if row["question"] != j or row["limit"] != 32:
                            raise ValueError("Wrong donor or cap")
                        correct_request(
                            src, row, selected, photo, rows[j]["question"], proc, mode
                        )
                        answer = responses.replay(z, row, seen)
                        diagnostics["answers"] += 1
                        diagnostics["physical_decisions"] += len(answer.decisions)
                        timing[mode].append(row["seconds"])
                        if mode == "direct":
                            old = item["views"]["intact"]
                            diagnostics.update(
                                compare(
                                    old["record"]["feedback"], row["record"]["feedback"]
                                )
                            )
                            diagnostics["equal_packets"] += int(
                                old["marks"] == row["marks"]
                                and old["packet"] == row["packet"]
                            )
                            if {
                                k: old[k]
                                for k in ("camera", "rgb", "limit", "question")
                            } != {
                                k: row[k]
                                for k in ("camera", "rgb", "limit", "question")
                            }:
                                raise ValueError("Unmatched direct question")
                        if mode not in s.FRAMES:
                            continue
                        if blob.tell() != row["offset"]:
                            raise ValueError("Incorrect recording address")
                        raw = blob.read(4 * r.HEADS * hw[0] * hw[1])
                        if c.digest(raw) != row["observation"]:
                            raise ValueError("Signal changed")
                        x = np.frombuffer(raw, "<f2").reshape(2, -1, r.HEADS)
                        table = check_maps(x, hw, photo.size, row["regions"], weights)
                        diagnostics["regions"] += len(table)
                        for arm, rec in row["regions"].items():
                            diagnostics["uncertain"] += rec["uncertain"]
                            peak[arm] = max(peak[arm], rec["residual"])
                        if mode == "intact":
                            selected = full(table["paired"], photo.size)
                            initial = x[0].copy()
                            before = table["before"]
                        elif mode == "exchanged":
                            diagnostics["early_cells"] += initial.size
                            diagnostics["early_drift"] += int((initial != x[0]).sum())
                            diagnostics["early_change"] += int(
                                not np.array_equal(initial, x[0])
                            )
                            peak["early_absolute"] = max(
                                peak["early_absolute"],
                                float(abs(initial.astype(float) - x[0]).max()),
                            )
                            diagnostics["early_regions_changed"] += int(
                                not np.array_equal(before, table["before"])
                            )
                    if (i + 1) % 128 == 0:
                        print(
                            "checked",
                            i + 1,
                            round(c.cost(start)["wall_s"], 2),
                            flush=True,
                        )
                if (
                    blob.read(1)
                    or sorted(z.namelist()) != sorted(k + ".eqg" for k in seen)
                    or len(seen) != part["packets"]
                ):
                    raise ValueError("Unaddressed data")
    if next(allrows, None) is not None or diagnostics["answers"] != closed["calls"]:
        raise ValueError("Incomplete closure")
    if diagnostics["requests"] != s.SUBSET or diagnostics["regions"] != 18 * s.VALID:
        raise ValueError("Incomplete intervention")
    time = {
        k: {
            u: dict(
                median=float(np.median([q[u] for q in series])),
                total=sum(q[u] for q in series),
            )
            for u in series[0]
        }
        for k, series in timing.items()
    }
    s.release(
        "seal",
        start,
        bound,
        emit=pin,
        source=closed["source"],
        fit=closed["fit"],
        timing=time,
        verified=diagnostics,
        peak=peak,
        overhead_test=diagnostics["same"] == diagnostics["equal_packets"] == s.SUBSET,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
