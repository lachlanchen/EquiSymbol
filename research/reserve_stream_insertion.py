"""Reserve cross-wording probes before a new visual reader sees an example."""

from collections import Counter
from time import perf_counter
from research.stream_referents import (
    PUB as OLD,
    HOME as LOCAL,
    RESERVE,
    EXCLUSIONS,
    ANSWERS,
    inputs,
    sha,
    h,
    read,
    write,
    cpu,
    receipt,
    STAGES,
    previous,
)
from research import stream_insertion_asks as text

PUB = OLD / "insertion"
ROOT = LOCAL / "insertion"
PLAN = PUB / "plan.md"
REGISTER = PUB / "selection.json"
PROMPTS = ROOT / "queries.json"
FIRST = "7c407dd9ac6d04df3eae3a72d5a9c0c663952f41af2552dd2befb49dbf9c3d7b"
RULE = "c74a23fd46982959ea0b82744d5ab9d98d63c836ec741b3b89d96d07b5e4dc71"


def roster():
    if not __debug__ or sha(PLAN) != RULE:
        raise ValueError("Changed test plan")
    inputs(FIRST)
    assert sha(ANSWERS) == read(RESERVE)["answers"]
    prior = set(read(EXCLUSIONS)["questions"]) | set(read(previous.HOLD)["queries"])
    examples = read(ANSWERS)["entries"]
    forms = text.FORMS
    assert len(forms) == len(set(forms)) == 32
    assert len(examples) == len(set(t["family"] for t in examples)) == 256
    cases = []
    queries = []
    seen = set()
    titles = sorted(range(len(examples)), key=lambda i: h("two-forms/841601/" + examples[i]["id"]))
    for j, i in enumerate(titles):
        item = examples[i]
        c = item["raw"]["c"]
        assert c not in "山人日水明馬马保鸟鳥"
        for f in (j % 32, (j + 7 + 2 * (j // 32)) % 32):
            template = forms[f]
            assert all(template.count("{" + s + "}") == 1 for s in "abc")
            for r in (0, 1):
                a, b = [STAGES[x["stage"]][1] for x in item["items"][:: 1 - 2 * r]]
                q = template.format(c=c, a=a, b=b)
                assert len(q) <= 256 and h(q) not in prior
                if h(q) in seen:
                    raise ValueError("Repeated probe")
                seen.add(h(q))
                queries.append(q)
                cases.append(
                    dict(
                        id=len(cases),
                        family=i,
                        form=f,
                        reverse=r,
                        group=item["family"],
                        digest=h(q),
                        images=item["targets"][:: 1 - 2 * r],
                    )
                )
    assert set(Counter(r["family"] for r in cases).values()) == {4}
    assert set(Counter(r["form"] for r in cases).values()) == {32}
    return cases, queries


def pins():
    return dict(previous=FIRST, plan=RULE, forms=sha(text.__file__), source=sha(__file__))


def verified(pin):
    if not __debug__ or not pin or sha(REGISTER) != pin:
        raise ValueError("Need the frozen illustrated roster")
    d = read(REGISTER)
    assert pins() == d["pins"] and sha(PROMPTS) == d["queries"]
    qs = read(PROMPTS)
    assert len(qs) == 1024 and all(h(q) == r["digest"] for q, r in zip(qs, d["cases"], strict=True))
    return d, qs


def main():
    start = perf_counter()
    cg = cpu()
    assert not REGISTER.exists() and not PROMPTS.exists()
    cases, qs = roster()
    ROOT.mkdir(parents=True, exist_ok=True)
    write(PROMPTS, qs)
    write(
        REGISTER,
        dict(
            pins=pins(),
            cases=cases,
            queries=sha(PROMPTS),
            length=[min(map(len, qs)), max(map(len, qs))],
            resources=receipt(cg, start),
        ),
    )
    assert verified(sha(REGISTER))[1] == qs
    print(sha(REGISTER))


if __name__ == "__main__":
    main()
