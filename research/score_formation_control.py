"""Paired comparison of terminal models differing in the second pictured view."""

import re
from pathlib import Path
import numpy as np
from research.chat_assets import checksum
from research.formation_views import DATA, REPORT
from research.historical_bilingual import FOLDER, normalized, read
from research.score_formation_views import grade
from research.vision_data import atom


def score():
    bank = {r["head"]: r for r in read(DATA / "test.json")}
    old = {r["head"]: r for r in read(FOLDER / "rows.json") if r["split"] == "test"}
    tables = {}
    for name in ("repeat", "candidate"):
        table = {}
        for row in read(REPORT / (name + ".json")):
            head, view = row["head"], row["view"]
            if (head, view) in table:
                raise ValueError("Duplicate evaluation")
            if view == "bilingual":
                ref = old[head]
                txt = normalized(row["text"])
                en = any(
                    re.search(
                        r"(?<![a-z])" + re.escape(normalized(w)) + r"(?![a-z])", txt
                    )
                    for w in re.split("[;,]", ref["english"])
                    if w.strip()
                )
                score = dict(english=en, joint=en and normalized(ref["chinese"]) in txt)
            else:
                score = grade(bank[head], row)
            table[head, view] = (score, row["png"])
        tables[name] = table
    keys = set(tables["repeat"])
    if keys != set(tables["candidate"]) or len(keys) != len(bank) * 3 + len(old):
        raise ValueError("Mismatch in evaluation cohorts")
    contrasts = {}
    for view, fields in [
        ("full", ("joint", "formation", "stages")),
        ("exchanged", ("joint", "formation")),
        ("missing", ("abstains",)),
        ("bilingual", ("english", "joint")),
    ]:
        for field in fields:
            a = []
            b = []
            for key in sorted(keys):
                if key[1] != view:
                    continue
                x, h = tables["candidate"][key]
                y, k = tables["repeat"][key]
                if h != k:
                    raise ValueError("Mismatched image")
                a.append(int(x[field]))
                b.append(int(y[field]))
            d = np.array(a) - b
            qs = np.quantile(
                np.random.default_rng(61211).choice(d, (10000, len(d))).mean(axis=1),
                [0.025, 0.975],
            )
            contrasts[view + "_" + field] = dict(
                paired=sum(a),
                repeat=sum(b),
                n=len(a),
                gain=int(sum(d > 0)),
                loss=int(sum(d < 0)),
                interval=qs.tolist(),
            )
    atom(
        REPORT / "view-control.json",
        dict(
            contrasts=contrasts,
            registration=checksum(Path("research/formation-view-control.md")),
            fit=[checksum(REPORT / f) for f in ("fit.json", "repeat-fit.json")],
            outputs=[checksum(REPORT / f) for f in ("candidate.json", "repeat.json")],
        ),
    )
    print(contrasts)


if __name__ == "__main__":
    score()
