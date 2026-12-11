"""Break down frozen trial grades by source history, question wording and phenomenon."""

from research.formation_views import REPORT
from research.historical_bilingual import read
from research.score_formation_views import grade
from research.vision_data import atom
from research.chat_assets import checksum


def counts(rows):
    keys = ("formation", "joint", "stages", "reverse", "eos")
    return dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in keys})


def main():
    result = read(REPORT / "results.json")
    bank = {r["head"]: r for r in result["expected"]}
    strata = {}
    for arm in ("candidate", "repeat", "general", "bilingual"):
        rows = [r for r in read(REPORT / (arm + ".json")) if r["view"] == "full"]
        splits = {}
        for r in rows:
            target = bank[r["head"]]
            g = grade(target, r)
            for key in (
                target["kind"],
                "earlier_kyoto" if target["prior_kyoto"] else "outside_earlier_kyoto",
            ):
                splits.setdefault(key, []).append(g)
        strata[arm] = {k: counts(v) for k, v in splits.items()}
    reword = {}
    for arm in ("candidate", "repeat"):
        alt = read(REPORT / (arm + "-paraphrase.json"))
        matched = {
            r["head"]: r for r in read(REPORT / (arm + ".json")) if r["view"] == "full"
        }
        if len(alt) != 12 or any(r["png"] != matched[r["head"]]["png"] for r in alt):
            raise ValueError(
                "Prompt transfer did not use the same twelve pictured sources"
            )
        reword[arm] = dict(
            original=counts([grade(bank[r["head"]], matched[r["head"]]) for r in alt]),
            reworded=counts([grade(bank[r["head"]], r) for r in alt]),
            outputs_sha256=checksum(REPORT / (arm + "-paraphrase.json")),
        )
    atom(REPORT / "breakdown.json", dict(strata=strata, paraphrases=reword))
    print(reword)


if __name__ == "__main__":
    main()
