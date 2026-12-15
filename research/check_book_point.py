"""Replay both complete cohorts, including the pixels behind every reported address."""

from __future__ import annotations
from collections import Counter
import sys

import fitz
import numpy as np
import torch
from safetensors.torch import load_file

from radial.ilm import point
from radial.ilm.ink import MAX_SPAN
from radial.stream_folio import Glyph, Folio
from radial.stream_scroll import Address
from radial.ilm.language import Input
from research.ilm_book_addresses import (
    read,
    write,
    sha,
    check,
    bounds,
    PREPARE,
    roster,
    HOME,
    AYTO,
    unpack,
    digest,
    render,
)
from research.ilm_book_inputs import request
from research import ilm_book_training as plan
from research import emit_book_point as release
from research.ilm_book_controls import Geometry
from research.ilm_book_ocr import lines, find

VERIFIED = HOME / "verified.json"


def source_lines(x, idx):
    return point.Field(torch.from_numpy(x)[None], torch.from_numpy(idx)[None])


def query_output(net, keys, counts, page, blind, compare):
    for i in range(0, len(keys), 4):
        x = torch.as_tensor(keys[i : i + 4]).unsqueeze(0)
        if blind:
            x = torch.zeros_like(x)
        request = point.Request(x, torch.as_tensor(counts[i : i + 4])[None])
        with torch.inference_mode():
            h = net.describe(page, request)
            scores = net.scores(h, page.lines)[0].double().numpy()
        # Resolve addresses under a separate, scalar-normalized categorical comparison.
        for result, proposed in zip(scores, compare[i : i + 4], strict=True):
            for j, (v, expected) in enumerate(zip(result, proposed["index"], strict=True)):
                k = int(np.argmax(v))
                observed = -2 if k == len(v) - 1 else k
                check(observed == expected, "different winner")
                weights = np.exp(v - v[k])
                total = weights.sum()
                yield max(
                    abs(1.0 / total - proposed["posterior"][j]),
                    abs(weights[-1] / total - proposed["absent"][j]),
                )


def verify_cell(index, item, cells, boxes, line):
    if index == -2:
        check(item is None, "unexpected returned crop")
        return False
    start, width = divmod(index, MAX_SPAN)
    width += 1
    pos, errors = Address.receive(bytes.fromhex(item["packet"]))
    check(
        (start, width) == (pos.left, pos.length) == (item["start"], item["width"]) and not any(errors),
        "address packet",
    )
    end = start + width
    check(0 <= start < end <= len(cells) and line[start] == line[end - 1], "line containment")
    span = cells[start:end]
    check(Folio(tuple(span)).fingerprint == item["visual"], "returned pixels")
    check(tuple(item["box"]) == tuple(bounds(boxes[start:end].tolist())), "rectangle")
    return True


def verify_page(row, page, source, config, doc, press, nets, geo, threshold, heads):
    stats = Counter()
    leaf = source["pdf_page"]
    im = render(doc[leaf - 1], source)
    rgb = im.convert("RGBA")
    check(
        row["source"] == source["source"] == page["source"] and row["page"] == page["page"] == leaf,
        "leaf",
    )
    with np.load(plan.data_path(page)) as stored:
        check("answers" not in stored.files, "unlabelled")
        x = stored["phase"]
        b = stored["phase_boxes"]
        lines0 = stored["phase_lines"]
        cells = [Glyph.from_image(rgb.crop(tuple(v))) for v in b.tolist()]
        from hashlib import sha256

        h = sha256(b"folio/1")
        for c in cells:
            h.update(bytes.fromhex(c.digest))
        check(h.hexdigest() == row["visual"] == page["visual"]["phase"], "actual complete page")
        query = stored["query"]
        length = stored["length"]
    ocr = lines((release.STORE / f"{leaf}.tsv").read_bytes(), im.size)
    target = list(unpack(config))
    pos = [v["id"] for v in source["entries"]]
    check(pos == [s["id"] for s in page["cases"]], "same keys")
    alt = [s["alternative"] for s in page["cases"]]
    glyph_hashes = [request(press, heads[i], source["part"]) for i in pos + alt]
    expected_rows = 2 * len(pos)
    check(len(target) == 2 * expected_rows, "roster")
    field = source_lines(x, lines0)
    drift = 0.0
    for k, face in enumerate(release.FACES):
        rows = target[k * expected_rows : (k + 1) * expected_rows]
        prompts = query[:, k]
        raw = list(geo.rank(x, lines0, prompts, length))
        for name in nets:
            for blind in (False, True):
                m = name + ("-blind" if blind else "")
                err = list(
                    query_output(nets[name], prompts, length, field, blind, [q["arms"][m] for q in rows])
                )
                check(len(err) == 2 * expected_rows, "all modelled roles")
                drift = max(drift, max(err))
                stats["float_laws"] += len(err)
        for i, (t, ask, recipient) in enumerate(zip(rows, pos + alt, pos + pos, strict=True)):
            check(
                t["id"] == recipient
                and t["query"] == ask
                and t["positive"] == (i < len(pos))
                and t["face"] == face
                and t["visual"] == glyph_hashes[i][k].fingerprint,
                "question",
            )
            check(len(glyph_hashes[i][k]) == int(length[i]), "key size")
            best, s = raw[i]
            check(
                t["arms"]["raw"]["similarity"] == s
                and t["arms"]["raw"]["index"] == (list(best) if s >= threshold else [-2, -2]),
                "silhouettes",
            )
            for name, record in t["arms"].items():
                stats["action_pairs"] += 1
                if name == "ocr":
                    for ref, check_box in zip(find(ocr, heads[ask]), record["parts"], strict=True):
                        check(
                            check_box
                            == (
                                None
                                if ref is None
                                else dict(box=list(ref), pixel=digest(im.crop(ref).tobytes()))
                            ),
                            "conventional pixels",
                        )
                        stats["conventional_boxes" if ref else "conventional_absence"] += 1
                else:
                    for idx, returned in zip(record["index"], record["parts"], strict=True):
                        ok = verify_cell(idx, returned, cells, b, lines0)
                        stats["returned" if ok else "absent"] += 1
    return stats, drift


def validated(pin, proof):
    check(
        proof
        and sha(VERIFIED) == proof
        and read(VERIFIED)["release"] == pin
        and read(VERIFIED)["checked"],
        "independent check required",
    )
    return release.emitted(pin)


def main(pin):
    then = release.begin()
    check(not VERIFIED.exists(), "prior audit")
    head, files = release.emitted(pin)
    allocation = plan.inputs(read(plan.REG)["ledger"])
    fixed = head["raw"]
    geo = Geometry(fixed["ratio"], fixed["gap"], fixed["width"])
    readers = {}
    for arm in plan.FITS:
        model = point.Point(arm == "learned")
        model.load_state_dict(load_file(str(plan.paths(arm)[1] / "weights.safetensors")))
        readers[arm] = model.eval()
    press = Input("trained")
    groups = {}
    error = 0.0
    with fitz.open(AYTO) as doc:
        for split in release.COHORT:
            rows = head["splits"][split]["pages"]
            cases = roster(sha(PREPARE), split)
            pages = [q for q in allocation["pages"] if q["part"] == split]
            heads = {s["id"]: s["head"] for item in cases for s in item["entries"]}
            stats = Counter()
            for r, p, s in zip(rows, pages, cases, strict=True):
                c, v = verify_page(
                    r, p, s, files[r["page"]], doc, press, readers, geo, fixed["threshold"], heads
                )
                stats.update(c)
                error = max(error, float(v))
                stats["pages"] += 1
                if stats["pages"] % 4 == 0:
                    print(split, stats["pages"], stats["action_pairs"], error, flush=True)
            check(
                stats["action_pairs"] == len(heads) * 2 * len(release.FACES) * len(release.METHODS),
                "case accounting",
            )
            check(
                stats["conventional_boxes"]
                + stats["conventional_absence"]
                + stats["returned"]
                + stats["absent"]
                == 2 * stats["action_pairs"],
                "all addresses",
            )
            groups[split] = stats
    check(error < 1.0e-4 and sha(release.FREEZE) == pin, "unexpected posterior or drift")
    write(
        VERIFIED,
        dict(release=pin, checked=True, counts=groups, max_abs_posterior=error, cost=release.cost(then)),
    )
    print(sha(VERIFIED), groups, error)


if __name__ == "__main__":
    main(*sys.argv[1:])
