"""Install the fifth wheel twice-built, compare every earlier exercise and release atomically."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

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

HOME = old.HOME / "relations"
PLAN = "7d573d476e915ba0d3c5f0d61ee2504a3e2f7f7a4b70963ab9983eceb2f58f8c"
FOURTH = "b23b4b1615129fc3bbdff54880fc002133cab3ef22d0f7ec04931da9995ab031"
PROBE = Path("research/probe_ilm_fifth.py")
API = Path("evidence/stream-v1/page-encoder/writing/feedback/external/interface.json")
OPTICAL = Path("models/glyph-stream/impressions/relations/604223-native.safetensors")
MODEL = "ce6118d24c41b09f355bba247ad052786d140bd8bdfc4787078ff1674b6e8b12"


def pins():
    return {
        **old.hashes(),
        **{
            str(p): digest(p)
            for p in [
                PROBE,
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
    ]:
        r = read(home / "isolation.json", pin)
        assert not tests or r["previous"] == tests[-1][0]
        tests.append((pin, r))
        assert digest(dest / r["archive"]["path"]) == r["archive"]["sha256"]
    first, second, third, fourth = [r for _, r in tests]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        assert not work.is_relative_to(prior.TREE)
        a, b = [build(work, i) for i in range(2)]
        assert a.name == "equisymbol_ilm-0.5.0-py3-none-any.whl" and a.read_bytes() == b.read_bytes()
        pkg = work / "installed"
        prior.spawn(
            [*PIP, "install", "--no-index", "--no-deps", "--no-compile", "--target", str(pkg), str(a)],
            work,
        )
        meta = prior.inspect(a, pkg)
        # pip records the temporary absolute wheel URL only in the installed byte total.
        assert meta.keys() == api["archive"].keys()
        assert all(v == api["archive"][k] for k, v in meta.items() if k != "installed")
        with ZipFile(a) as z, ZipFile(dest / fourth["archive"]["path"]) as oldzip:
            assert sha256(z.read("equisymbol/" + str(OPTICAL))).hexdigest() == MODEL
            for entry in oldzip.namelist():
                if not entry.startswith("equisymbol/"):
                    continue
                assert entry in z.namelist()
                if entry.startswith("equisymbol/models/"):
                    assert z.read(entry) == oldzip.read(entry)
            for mod in (
                "choices",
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
        assert pins() == bound
        cost = receipt(group, start)
        assert cost["swap_bytes"] == 0 and cost["seconds"] < 1800
        result = dict(
            plan=PLAN,
            code=bound,
            interface=api_pin,
            previous=FOURTH,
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
