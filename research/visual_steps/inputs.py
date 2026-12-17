"""Source-only requests for measuring single answers. No use of translation references."""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import tarfile
from zipfile import ZipFile

from equisymbol import visual_steps as steps, write_tied as user, write_recorded
from research.stream_legend import read, sha
from research.tied_writing import workbench as bench
from research.tied_writing.workbench import c, free, news, decision

PUBLIC = Path("evidence/stream-v1/visual-steps")
PRIVATE = Path(".local/stream-v1/visual-steps")
PLAN = "d85e61ade94a6dc9ea596459173cbce0b51999ee3e37da614333719eabe8d5f1"
NEWS = "9e8ea917504badfb3a2717f20a9f90553736f47f6f7fa7676200405da86142dc"
TRIAL = "060b8ce147ac37d81b6331e52300ed84b7a83aca637941f106d575a5bfeaa3b6"
PREFLIGHT = PUBLIC / "preflight.json"
CLOSURE = PUBLIC / "execution.json"
RESULT = PUBLIC / "result.json"
ORDER = ("ordinary", "recorded")
REQUESTS = PRIVATE / "times.jsonl.gz"


def bind(*files):
    if not __debug__ or sha(PUBLIC / "protocol.md") != PLAN:
        raise ValueError("Require the original benchmark protocol")
    return dict(
        design=PLAN,
        files={
            str(Path(p).resolve().relative_to(Path.cwd())): sha(p)
            for p in (
                steps.__file__,
                steps.paper.__file__,
                steps.body.__file__,
                steps.steps.__file__,
                steps.glyph.__file__,
                user.__file__,
                write_recorded.__file__,
                bench.__file__,
                c.interface.__file__,
                free.__file__,
                news.__file__,
                __file__,
                *files,
            )
        },
    )


def authorize(trial, pin, signature):
    if (
        not __debug__
        or not all([trial, pin, signature])
        or (sha(PREFLIGHT), sha(decision.PUBLIC), sha(bench.REPORT)) != (trial, pin, signature)
    ):
        raise ValueError("First complete the primary quality and interface work")
    pre = read(PREFLIGHT)
    if pre["runtime"] != bind() or not pre["agree"]:
        raise ValueError("Require a checked execution")
    report = read(decision.PUBLIC)
    verified = read(bench.REPORT)
    assert verified["protocol"] == bench.PLAN == sha(news.PUBLIC / "interface.md")
    assert verified["decision"] == pin and len(verified["cases"]) == 14
    assert report["code"] == sha(decision.__file__)
    assert verified["freeze"] == report["freeze"] == sha(c.FREEZE)
    assert report["fit"] == sha(c.e.REPORT) and verified["weights"] == read(c.e.REPORT)[
        "weights"
    ] == sha(user.HERE / "trained/writer.safetensors")
    assert verified["roster"] == report["news"] == NEWS == sha(news.MANIFEST)
    assert verified["sources"] == {Path(p).name: sha(p) for p in bench.CODE}
    return dict(
        preflight=trial,
        decision=pin,
        fit=report["fit"],
        interface=signature,
        writer=verified["weights"],
        news=NEWS,
        outputs=report["freeze"],
    )


@dataclass(frozen=True)
class Request:
    domain: str
    document: str
    group: str
    view: str
    text: str
    photo: bytes | None
    maximum: int

    @property
    def parts(self):
        return (self.text,) if self.photo is None else (self.photo, self.text)

    def identity(self):
        return dict(
            domain=self.domain,
            document=self.document,
            group=self.group,
            view=self.view,
            text=sha256(self.text.encode()).hexdigest(),
            photo=None if self.photo is None else sha256(self.photo).hexdigest(),
            maximum=self.maximum,
        )


def translations():
    # The signed IDs depend on the original paired references. Use raw
    # source-side SGML alone for document names, join by the exact prompt.
    assert sha(news.MANIFEST) == NEWS and sha(news.SOURCE) == news.SOURCE_SHA
    path = news.PANEL / "prompts.json"
    assert sha(path) == read(news.MANIFEST)["files"]["prompts"]
    index = defaultdict(list)
    with tarfile.open(news.SOURCE) as archive:
        for src, dest in news.ORDER:
            name = "sgm/newstest2020-" + src + dest + "-src." + src + ".sgm"
            items, n = news.markup(archive.extractfile(name).read(), src)
            assert (n, len(items)) == news.NUMBER[src]
            for doc, unit, source in items:
                index[news.base.old.translation(source, dest)].append((src, doc, unit))
    prompts = read(path)
    assert 1798 == len(prompts)
    consumed = set()
    taken = Counter()
    for item in prompts:
        assert set(item) == {"id", "prompt", "tokens"}
        matches = index[item["prompt"]]
        # Admission retained the first unblocked occurrence in file order.
        assert len(matches) > 0
        lang, doc, _ = matches[0]
        if taken[lang] >= 32 or (lang, doc) in consumed:
            continue
        assert len({(x, y) for x, y, _ in matches}) == 1, "Ambiguous document"
        consumed.add((lang, doc))
        taken[lang] += 1
        group = sha256((lang + "/" + doc).encode()).hexdigest()
        yield Request("translation", group, lang, "typed", item["prompt"], None, 192)
    assert taken == {"zh": 32, "en": 32}


def questions():
    _, docs, images = free.original.enrollment(free.STUDY)
    counts = Counter()
    assert len(docs) == len(images) == 512 and free.CAP == 48
    with ZipFile(free.STUDY.archive / "pages.zip") as pages:
        for doc, im in zip(docs, images, strict=True):
            k = doc["key"]
            assert doc["id"] == im["id"]
            if counts[k] >= 16:
                continue
            counts[k] += 1
            suffix = free.phrasing.reading("", doc["questions"][0], k[:2])
            for v in free.r.VIEWS:
                photo = pages.read(im[v])
                assert sha256(photo).hexdigest() == im[v]
                yield Request("reading", doc["id"], k, v, suffix, photo, 48)
    assert len(counts) == 4 and set(counts.values()) == {16}


def panel():
    items = list(translations()) + list(questions())
    assert len(items) == len({(p.document, p.view) for p in items}) == 192
    assert len({p.document for p in items}) == 128
    return items
