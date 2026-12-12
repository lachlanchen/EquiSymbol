"""Bind the shared dictionary subject independently of optical inference."""

from research.stream_plate_sources import PRIVATE, PUBLIC, reservation, read, write, sha

PAGE_PIN = "5232911b46dc0a1a391eeef2be99d3bbfe2329f12c6256a1247de83132296632"
NAMES = PRIVATE / "names.json"
FILE = PUBLIC / "names.json"
POLICY = PUBLIC / "reading-plan.md"
SIZES = {"fit": 67, "dev": 16, "test": 24}


def selected(part):
    rows = [
        r
        for r in reservation(PAGE_PIN)["rows"][part]
        if r["book"] in ("evolution-2", "evolution-supplement")
    ]
    if len(rows) != SIZES[part] or [x["ordinal"] for x in rows] != list(range(SIZES[part])):
        raise ValueError("Different study pages")
    return rows


def summary():
    data = read(NAMES)
    assert data.keys() == SIZES.keys()
    seen = set()
    parts = {}
    for part, n in SIZES.items():
        labels = data[part]
        rows = selected(part)
        assert len(labels) == len(rows) == n and all(
            isinstance(k, str) and len(k) == len(set(k)) for k in labels
        )
        letters = set("".join(labels))
        parts[part] = {
            "pages": len(labels),
            "first_names": len({a[0] for a in labels if a}),
            "variants": sum(len(a) > 1 for a in labels),
            "spellings": len(letters),
            "unresolved": labels.count(""),
            "earlier_subject_overlap": sum(bool(set(a) & seen) for a in labels),
        }
        seen.update(letters)
    return dict(
        pages=PAGE_PIN,
        policy=sha(POLICY),
        references=sha(NAMES),
        parts=parts,
        review="Header transcription checked against the original column and printed entry. Model review, no second human reader. Primary first, parenthesized alternatives inclusive. Display names only.",
    )


def references(part, pin):
    if not pin or sha(FILE) != pin or read(FILE) != summary():
        raise ValueError("Unverified column headings")
    return read(NAMES)[part]


if __name__ == "__main__":
    if FILE.exists():
        raise FileExistsError(FILE)
    result = summary()
    write(FILE, result)
    print(sha(FILE), result)
