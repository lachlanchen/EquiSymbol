"""Count real field-bearing messages and reject related rows before training."""

from collections import defaultdict, Counter
import gettext
from io import BytesIO
from pathlib import Path
import re
import sys
import struct
from equisymbol.local_glyphs import symbols as obj
from equisymbol.ink_translation import addresses as a
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import study as s
from .study import c, fi

ROOT = Path("/usr/share")
SOURCES = "sources.jsonl.gz"
QUESTION = "held.jsonl.gz"
ANSWER = "translations.jsonl.gz"
FIT = "train.jsonl.gz"
CHECK = "conditioning.jsonl.gz"
ALL = "intake.jsonl.gz"
HAND = "signs.json"


def identity(x):
    return c.digest(x.encode("utf-8"))


def catalogues():
    return sorted(
        p
        for root in ("locale", "locale-langpack")
        for p in (ROOT / root / "zh_CN/LC_MESSAGES").glob("*.mo")
        if p.is_file()
    )


def assets():
    return sorted((c.BASE / "point-and-read/examples").glob("*/compact/answer.eqg"))


def roster(folder):
    code = lexicon()
    used = set()
    addresses = []
    for f in folder:
        out = Carrier.receive(code, f.read_bytes())
        assert out.corrections == 0
        current = []
        for i, v in enumerate(out.ink.cells):
            if (
                code.known(v) is None
                and v.digest not in used
                and v.digest not in current
            ):
                current.append(v.digest)
                addresses.append(dict(file=str(f), cell=i, pixels=v.digest))
                if len(current) == 2 or len(addresses) == 16:
                    break
        used.update(current)
        if len(addresses) == 16:
            break
    return addresses


def family(label):
    name = re.search("[a-z]+", label.lower().removesuffix(".mo"))
    key = name.group(0) if name else "_"
    tag = identity("local-ink:20270102:" + key)
    n = int(tag, 16) % 10
    return tag, ("test" if n < 2 else "calibration" if n == 2 else "train")


def standard(x):
    return " ".join(x.casefold().split())


def eligible(x, y, ink, table):
    if not x or not y:
        return "empty"
    if not x.isascii() or not x.isprintable() or len(re.findall("[a-zA-Z]", x)) < 3:
        return "english"
    if len(x) > 240 or len(y) + 1 > 120:
        return "long"
    if not re.search("[一-鿿]", y):
        return "chinese"
    tags = obj.names(x)
    if not tags:
        return "no_fields"
    if len(set(tags)) > 8:
        return "many"
    if not all(z in ink.destination for z in y):
        return "target_ink"
    if len(table.encode(x.encode("ascii"))[0]) > 96:
        return "many_runs"
    return None


def intake(files, ink, table):
    manifests, rows = [], []
    used = set()
    stats = Counter()
    for p in files:
        k = str(p.relative_to(ROOT))
        digest = c.sha(p)
        tag, split = family(p.name)
        entry = dict(
            relative=k, sha=digest, size=p.stat().st_size, family=tag, split=split
        )
        manifests.append(entry)
        try:
            corpus = gettext.GNUTranslations(BytesIO(p.read_bytes()))
        except (ValueError, LookupError, OSError, struct.error, OverflowError) as exc:
            entry.update(error=type(exc).__name__)
            stats["unreadable"] += 1
            continue
        table0 = corpus._catalog
        entry.update(entries=len(table0))
        for n, (raw, tr) in enumerate(table0.items()):
            stats["offered"] += 1
            if not isinstance(raw, str):
                stats["plural"] += 1
                continue
            if not raw:
                stats["headers"] += 1
                continue
            x = a.printed(raw.rsplit(chr(4), 1)[-1])
            y = a.destination(tr)
            reason = eligible(x, y, ink, table)
            if reason:
                stats[reason] += 1
                continue
            old = standard(x)
            if old in used:
                stats["duplicate_source"] += 1
                continue
            used.add(old)
            key = identity(k + "\0" + raw)
            rows.append(
                dict(
                    id=key,
                    family=tag,
                    split=split,
                    catalogue=k,
                    ordinal=n,
                    head=raw,
                    source=x,
                    target=y,
                )
            )
    assert (
        sum(v for k, v in stats.items() if k not in ("offered", "unreadable"))
        + len(rows)
        == stats["offered"]
    )
    return manifests, rows, stats


def clean(rows, stats):
    links = defaultdict(set)
    for r in rows:
        links[standard(r["target"])].add(r["split"])
    kept = []
    for r in rows:
        if len(links[standard(r["target"])]) != 1:
            stats["shared_target"] += 1
        else:
            kept.append(r)
    return kept


def remove(rows, stats, ink, table):
    expected = {standard(r["source"]) for r in rows}
    answers = {standard(r["target"]) for r in rows}
    old_s = set()
    old_t = set()
    tokens = ink.names
    data = fi.course.open_data(fi.prior("course"))
    for line in data:
        n, _, m = line["meta"][:3]
        x = standard(table.unpack(line["clean"][:n].tolist()).decode("ascii"))
        if x in expected:
            old_s.add(x)
        y = standard("".join(tokens[i] for i in line["reply"][: m - 1].tolist()))
        if y in answers:
            old_t.add(y)
    kept = []
    for v in rows:
        hits = (standard(v["source"]) in old_s, standard(v["target"]) in old_t)
        if any(hits):
            stats[
                "inherited_both"
                if all(hits)
                else "inherited_source"
                if hits[0]
                else "inherited_answer"
            ] += 1
        else:
            kept.append(v)
    return kept, len(data)


def choose(rows, limit=512):
    groups = defaultdict(list)
    for r in rows:
        groups[r["family"]].append(r)
    order = [
        sorted(groups[g], key=lambda x: identity("software-page:20270102:" + x["id"]))
        for g in sorted(groups)
    ]
    selected = []
    for level in range(max(map(len, order), default=0)):
        for values in order:
            if level < len(values):
                selected.append(values[level])
                if len(selected) == limit:
                    return selected
    return selected


def summarize(rows):
    n = Counter()
    for v in rows:
        x, y = map(obj.names, (v["source"], v["target"]))
        n.update(
            dict(
                fields=len(x),
                order=int(x == y),
                multiset=int(Counter(x) == Counter(y)),
                distinct=len(set(x)),
                repeated=int(len(x) != len(set(x))),
                multiple=int(len(set(x)) > 1),
            )
        )
    return dict(rows=len(rows), families=len({v["family"] for v in rows}), **n)


def gate(result, shapes):
    tr, cal, te = map(result.__getitem__, ("train", "calibration", "test"))
    return dict(
        teaching=tr["rows"] >= 800 and tr["families"] >= 15,
        calibration=cal["rows"] >= 80,
        test=te["rows"] >= 160 and te["families"] >= 12,
        shapes=shapes >= 8,
    )


def main(pin):
    assert pin == s.CENSUS
    examples = assets()
    t, b = s.begin(
        "census",
        s.R / "census.py",
        *examples,
        fi.initial.R / "course.py",
        fi.initial.path("course"),
        fi.initial.path("book"),
        "equisymbol/visible_reply.py",
    )
    originals = catalogues()
    descriptions = fi.inventory()
    ink = a.Surface(descriptions["grid"])
    table = a.Runs(descriptions["runs"])
    manifest, rows, stats = intake(originals, ink, table)
    print(len(manifest), len(rows), "before cross-check", flush=True)
    rows = clean(rows, stats)
    rows, prior = remove(rows, stats, ink, table)
    assert (
        len(rows)
        + sum(v for k, v in stats.items() if k not in ("offered", "unreadable"))
        == stats["offered"]
    )
    signs = roster(examples)
    cohorts = {
        k: [r for r in rows if r["split"] == k]
        for k in ("train", "calibration", "test")
    }
    result = {k: summarize(v) for k, v in cohorts.items()}
    selected = choose(cohorts["test"])
    result["selected"] = summarize(selected)
    check = gate(result, len(signs))
    print(result, check, len(signs), flush=True)
    for x in manifest:
        c.check(ROOT / x["relative"], x["sha"])
    assert originals == catalogues()
    public = [
        dict(
            id=v["id"],
            source=identity(v["source"]),
            family=v["family"],
            split=v["split"],
            reference=identity(v["target"]),
        )
        for v in selected
    ]
    committed = [
        dict(id=v["id"], source=v["source"], family=v["family"]) for v in selected
    ]
    held = [dict(id=v["id"], target=v["target"]) for v in selected]
    ledger = {
        ALL: rows,
        FIT: cohorts["train"],
        CHECK: cohorts["calibration"],
        QUESTION: committed,
        ANSWER: held,
        SOURCES: manifest,
    }
    files = {k: c.rows(s.W / k, data) for k, data in ledger.items()}
    files[HAND] = c.save(s.W / HAND, signs)
    s.finish(
        "census",
        t,
        b,
        files=files,
        check=check,
        qualified=all(check.values()),
        shapes=len(signs),
        result=result,
        exclusions=stats,
        prior=prior,
        roster=public,
        catalogues=manifest,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
