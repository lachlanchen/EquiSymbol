"""Install the sixth wheel twice-built, compare every earlier exercise and release atomically."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys
import os
from . import check_ilm_fifth as fifth
from .render_ilm_questions import FONTS, print_page
from PIL import ImageFont

from . import check_ilm_release as old
from .check_ilm_release import (
    BASE,
    FIRST,
    SECOND,
    THIRD,
    prior,
    before,
    previous_check,
    PIP,
    build,
    digest,
    publish,
)
from .emit_stream_inline import cpu, receipt

HOME = fifth.HOME / "desk"
FIFTH = "1ca6d2bc70efbd6c01d1782c98a7481268ea1cbfb4b81b07dbacc10ac8c66d6b"
DESK = Path("research/probe_ilm_sixth.py")
ACCESS = Path("models/glyph-stream/access")
Q = "Please show 山 with its pinyin and tone. Print a bronze inscription example, followed by a seal script example, and quote the entry for the origin in English."
PLAN = "77f567f6a2ca1958086ac5cabc67c0e19f7a269b8553dc5cc2282e856d717eea"
FOURTH = "b23b4b1615129fc3bbdff54880fc002133cab3ef22d0f7ec04931da9995ab031"
PROBE = Path("research/probe_ilm_fifth.py")
API = Path("evidence/stream-v1/page-encoder/writing/feedback/external/interface.json")
OPTICAL = Path("models/glyph-stream/impressions/relations/604223-native.safetensors")
MODEL = "ce6118d24c41b09f355bba247ad052786d140bd8bdfc4787078ff1674b6e8b12"


def pins():
    return {
        **fifth.pins(),
        **{
            str(p): digest(p)
            for p in [
                PROBE,
                DESK,
                ACCESS / "subject.safetensors",
                ACCESS / "full.safetensors",
                Path("research/render_ilm_questions.py"),
                Path("research/check_ilm_fifth.py"),
                Path("radial/ilm/pointer_update.py"),
                Path("radial/ilm/library.py"),
                Path("radial/ilm/residual.py"),
                Path("radial/ilm/second_ink.py"),
                Path("radial/ilm/refinement.py"),
                Path(__file__),
                API,
                OPTICAL,
                Path("research/probe_ilm_feedback.py"),
                Path("research/check_ilm_feedback.py"),
                Path("radial/ilm/focus.py"),
                Path("radial/ilm/choices.py"),
                Path("radial/ilm/print_choice.py"),
                Path("radial/ilm/redraw.py"),
            ]
        },
    }


def read(p, pin):
    assert digest(p) == pin, p
    return json.loads(p.read_bytes())


def supply(data):
    # Same device as the source files, no second copies of either collection.
    from equisymbol.library import Dictionary, HERE, POINTER
    from equisymbol.desk import CORRECTION
    from equisymbol import BookInput

    base = Path(".local/stream-v1/ilm")
    weights = {}
    for name, src, files in [
        ("export", "redraw", ("writer.safetensors", "projection.safetensors")),
        ("library", "collection", ("fit.bits", "fit.db")),
    ]:
        (data / name).mkdir()
        for f in files:
            dst = data / name / f
            # All consumers open the existing data for reading only.
            os.link((base / src / f).resolve(strict=True), dst)
            weights[f] = digest(dst)
    assert digest(HERE / "subject.safetensors") == POINTER
    assert digest(CORRECTION[0]) == CORRECTION[1]
    with Dictionary(data / "library") as d:
        original = d(BookInput("trained").stream("山").visual)
        (data / "source.png").write_bytes(original.page.framed())
    screen, n = print_page(Q, ImageFont.truetype(str(FONTS["sans"]), 32, index=2))
    (data / "screen.png").write_bytes(screen)
    return dict(
        weights=weights,
        page=original.page.fingerprint,
        screen=digest(data / "screen.png"),
        rows=n,
        font=digest(FONTS["sans"]),
        photo=digest(data / "book.png"),
        pointer=POINTER,
        correction=CORRECTION[1],
    )


def main(target, api_pin):
    start = perf_counter()
    group = cpu()
    assert (
        __debug__ and not (HOME / "isolation.json").exists() and digest(HOME / "verification.md") == PLAN
    )
    bound = pins()
    api = read(API, api_pin)
    assert (
        api["code"] == bound["research/check_ilm_feedback.py"]
        and api["probe"] == bound["research/probe_ilm_feedback.py"]
        and not api["forbidden"]
        and api["picture"]["window_matched"]
        and api["cost"]["seconds"] < 1800
    )
    assert digest(OPTICAL) == MODEL
    dest = Path(target).resolve()
    tests = []
    for home, pin in [
        (BASE, FIRST),
        (before.HOME, SECOND),
        (previous_check.HOME, THIRD),
        (old.HOME, FOURTH),
        (fifth.HOME, FIFTH),
    ]:
        r = read(home / "isolation.json", pin)
        assert not tests or r["previous"] == tests[-1][0]
        tests.append((pin, r))
        assert digest(dest / r["archive"]["path"]) == r["archive"]["sha256"]
    first, second, third, fourth, five = [r for _, r in tests]
    with TemporaryDirectory(dir=prior.TREE.parent) as tmp:
        work = Path(tmp)
        assert not work.is_relative_to(prior.TREE)
        a, b = [build(work, i) for i in range(2)]
        assert a.name == "equisymbol_ilm-0.6.0-py3-none-any.whl" and a.read_bytes() == b.read_bytes()
        pkg = work / "installed"
        prior.spawn(
            [*PIP, "install", "--no-index", "--no-deps", "--no-compile", "--target", str(pkg), str(a)],
            work,
        )
        meta = prior.inspect(a, pkg)
        # pip records the temporary absolute wheel URL only in the installed byte total.
        assert meta.keys() == api["archive"].keys()
        assert meta["archive"] < (30 << 20)
        with ZipFile(a) as z, ZipFile(dest / five["archive"]["path"]) as oldzip:
            assert sha256(z.read("equisymbol/" + str(OPTICAL))).hexdigest() == MODEL
            for entry in oldzip.namelist():
                if not entry.startswith("equisymbol/"):
                    continue
                assert entry in z.namelist()
                if entry.startswith("equisymbol/models/"):
                    assert z.read(entry) == oldzip.read(entry)
            for mod in (
                "choices",
                "desk",
                "edition",
                "library",
                "optics",
                "consult",
                "radial/ilm/residual",
                "radial/ilm/second_ink",
                "radial/ilm/pointer_update",
                "feedback",
                "compact",
                "relations",
                "radial/ilm/focus",
                "radial/ilm/compact_lookup",
            ):
                assert "equisymbol/" + mod + ".py" in z.namelist()
        data = work / "inputs"
        data.mkdir()

        def pair(path):
            one = prior.probe(prior.TREE, data, path)
            two = prior.probe(pkg, data, path)
            assert one == two, (path, [k for k in one if one[k] != two.get(k)])
            print("matched", path, flush=True)
            return two

        books = pair(old.PROBE)
        assert books == second["matching"] == fourth["matching"]
        original = prior.roster(prior.BOOK, "fit")[0]
        with prior.fitz.open(prior.AYTO) as doc:
            prior.render(doc[original["pdf_page"] - 1], original).save(data / "book.png")
        assert digest(data / "book.png") == first["inputs"]["photo"] == api["picture"]["source"]
        (data / "examples.jsonl").write_bytes(prior.COURSE.read_bytes())
        relation = pair(PROBE)
        assert (
            relation["default"] == MODEL
            and relation["photo"] == api["picture"]["focus"]["original"]["source"]["visual"]
        )
        assert pair(old.OPEN) == fourth["alphabet"]
        assert pair(old.EXTRA) == third["documents"] == fourth["documents"]
        bare = prior.probe(prior.TREE, data)
        rep = prior.probe(pkg, data)
        train = rep.pop("training")
        files = rep.pop("opened")
        bare.pop("opened")
        assert train == first["train"] and bare == rep == first["matching"]
        external = prior.tokenizer(work, pkg)
        assert external == first["external"]
        assert relation == five["relations"] and five["interface"] == api_pin
        fixtures = supply(data)
        desk = pair(DESK)
        assert not desk["forbidden"] and desk["illustrated"]["page"] == fixtures["page"]
        assert desk["training_page"]["page"] == fixtures["page"]
        assert desk["correction"] == fixtures["correction"]
        assert desk["lifts"] > 0 and desk["absent"]["status"] == "absent"
        assert pins() == bound
        cost = receipt(group, start)
        assert cost["swap_bytes"] == 0 and cost["seconds"] < 1800
        result = dict(
            plan=PLAN,
            code=bound,
            interface=api_pin,
            previous=FIFTH,
            fixtures=fixtures,
            desk=desk,
            earlier=[k for k, _ in tests],
            identical_builds=2,
            archive=meta,
            relations=relation,
            all_previous_matched=True,
            external=external,
            legacy_files=files,
            cost=cost,
        )
        publish(dest / a.name, a.read_bytes())
        assert digest(dest / a.name) == meta["sha256"]
        publish(
            HOME / "isolation.json",
            (
                json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            ).encode(),
        )
        print(digest(HOME / "isolation.json"), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
