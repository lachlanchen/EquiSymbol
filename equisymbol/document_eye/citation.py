"""Open a cited printed sheet without another search or a client-supplied path.

An old answer cannot confer new access. Only editions mounted in this workspace
are addressable. Read back the registered original and test its physical pixels
against both the directory and the citation. The writer gets a picture alone.
"""

from . import books, pages


def reopen(ref, plates, fields):
    if not isinstance(ref, dict) or set(ref) != {"id", "number", "pdf", "raster"}:
        raise ValueError("Use an intact dictionary page reference")
    key = ref["id"]
    number = books.valid_page(ref["number"])
    if not isinstance(key, str) or not key:
        raise ValueError("Choose a registered edition")
    if plates is not None and key in plates.details:
        from . import plate_index

        doc = plates.details[key]
        title = doc["name"]
        pdf = doc["original"]
        n = doc["count"]
        if not (number <= n and pdf == ref["pdf"]):
            raise ValueError("Different historical edition or page")
        expected = plates.catalog.by_id[key, number]["record"]["raster"]
        path = plates.sources[key]
        if path.is_symlink() or books.checksum(path) != pdf:
            raise ValueError("Historical PDF has changed")
        with plate_index.opened(path) as source:
            observation = plate_index.picture(source, number)
    elif fields is not None and key in fields.editions:
        doc = fields.editions[key]
        title = doc.title
        pdf = doc.index.pdf
        n = len(doc.index.details)
        if not (number <= n and pdf == ref["pdf"]):
            raise ValueError("Different dictionary or page")
        expected = doc.index.details[number - 1]["rgb"]
        observation = doc.render(number)
    else:
        raise ValueError("Open the original edition in this session")
    if expected != ref["raster"] or pages.identity(observation) != expected:
        raise ValueError("The registered sheet differs from this reference")
    photo = pages.photo(observation)
    # Distinguish the original single-channel digest from that of the
    # three-channel writer input, even when they show identical ink.
    return photo, dict(
        book=title,
        number=number,
        count=n,
        edition=key,
        pdf=pdf,
        raster=expected,
        rgb=pages.identity(photo),
        rank=None,
        origin="printed",
    )
