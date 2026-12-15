"""Verify the matched schedule and account for training, projections and emissions."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

PUBLIC = Path("evidence/stream-v1/jepa/semantics")


def energy(a, b):
    (first,) = a["boards"]
    (last,) = b["boards"]
    assert b["time"] > a["time"] and first["uuid"] == last["uuid"]
    mj = last["millijoules"] - first["millijoules"]
    assert mj > 0
    return mj


def summarize():
    files = {}

    def read(k, expected=None):
        d = (PUBLIC / (k + ".json")).read_bytes()
        pin = sha256(d).hexdigest()
        if expected:
            assert expected == pin
        files[k] = pin
        return json.loads(d)

    counted = read("recount")
    r = read("result", counted["result"])
    v = read("verified", r["verified"])
    e = read("freeze", r["predictions"])
    assert r["replay"] == counted["matched_control"]
    assert v["predictions"] == files["freeze"]
    assert counted["counts"]["responses"] == v["checks"]["returns"] == 81024
    assert v["checks"]["top_ties"] == 0
    b = e["bindings"]
    plan = read("jobs", b["registration"])
    mentor = read("mentor", plan["teacher"])
    source = read("pages", mentor["pages"])
    counts = source["counts"].values()
    assert sum(i["marks"] for i in counts) == mentor["marks"]
    assert mentor["stored"] == mentor["marks"] * 64 * 2
    assert len(plan["modes"]) == 4 and len(plan["seeds"]) == 3
    phases = {}
    masks = {}
    totals = []
    targets = []
    for arm in plan["modes"]:
        records = []
        for seed in plan["seeds"]:
            name = arm + "-" + str(seed)
            fit = read("fits/" + name, b["terminals"][name])
            assert fit["registration"] == files["jobs"] and fit["name"] == name
            assert (
                fit["steps"] == 14830
                and fit["parameters"]["total"] == 381666
                and fit["cost"]["swap"] == 0
            )
            (run,) = fit["runs"]
            assert run["start"] == 0 and name in run["batch"]
            a, c = run["board_before"], run["board_after"]
            assert run["device"] == a["boards"][0]["id"]
            phases.setdefault(run["invocation"], []).append((run["device"], a["time"], c["time"]))
            assert masks.setdefault(seed, fit["masks"]) == fit["masks"]
            probe = fit["probe"]
            assert probe["invariant"] and probe["prediction"]["n"] == probe["effect"]["n"] == 12262
            targets.append(probe["effect"]["effective_rank"])
            records.append(
                dict(
                    steps=fit["steps"],
                    positions=fit["masks"],
                    train_seconds=fit["train_seconds"],
                    peak_bytes=fit["cost"]["allocated"],
                    millijoules=energy(a, c),
                    rank=probe["prediction"]["effective_rank"],
                    aligned_cos=probe["true"],
                    displaced_cos=probe["displaced"],
                )
            )
        totals += records
    assert len(phases) == 6 and len(totals) == 12
    for batch in phases.values():
        assert sorted(z[0] for z in batch) == [0, 1]
        assert max(z[1] for z in batch) < min(z[2] for z in batch)
    assert max(targets) - min(targets) < 1e-6
    return dict(
        code=sha256(Path(__file__).read_bytes()).hexdigest(),
        files=files,
        registered_steps=sum(i["steps"] for i in totals),
        teacher=dict(
            parameters=mentor["parameters"],
            sites=mentor["marks"],
            slots=mentor["stored"] // 2,
            millijoules=energy(mentor["board_before"], mentor["board_after"]),
            seconds=mentor["teacher_seconds"],
        ),
        students=dict(
            seconds=sum(i["train_seconds"] for i in totals),
            millijoules=sum(i["millijoules"] for i in totals),
            positions=sum(i["positions"] for i in totals),
            peak_bytes=max(i["peak_bytes"] for i in totals),
        ),
        check=dict(
            target_rank_mean=mean(targets),
            by_mode={
                name: {
                    k: mean(row[k] for row in totals[j * 3 : j * 3 + 3])
                    for k in ("rank", "aligned_cos", "displaced_cos")
                }
                for j, name in enumerate(plan["modes"])
            },
        ),
        emission=dict(millijoules=energy(*e["board"]), seconds=e["cost"]["wall_seconds"]),
        scope="Summed per-board counters include concurrent activity. Student times are rank-seconds.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    path = PUBLIC / "account.json"
    data = summarize()
    payload = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if not path.exists():
        with path.open("x") as out:
            out.write(payload)
    assert path.read_text() == payload
    print(data["students"], data["check"])
