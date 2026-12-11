"""Apply the reading registration's paired reading and retention criteria."""
import argparse
import json
from pathlib import Path

from research.native_glyph_data import put, read, sha

ROOT = Path("evidence/native-grounded-v1")
MODEL = Path(".local/native-glyph-v1/grounded/terminal")
ASSETS = Path("models/native-glyph")


def require(check, message):
    if not check:
        raise ValueError(message)


def select(pin):
    fit, audit, release = [read(p) for p in (ROOT/"fit.json", ROOT/"audit.json", MODEL/"release.json")]
    require(pin == fit["weights"] == audit["weights"] == release["weights"] == sha(MODEL/"model.safetensors"),
            "The nominated weights do not match the trained and audited checkpoint")
    require(audit["fit"] == sha(ROOT/"fit.json") and fit["step"] == 15042, "Incomplete training audit")
    require(audit["browser"] == sha(ROOT/"browser/parity.json"), "Browser verification differs")
    require(fit["bindings"][str(ROOT/"protocol.md")] == sha(ROOT/"protocol.md"), "Reading protocol changed")
    old = fit["parent"]
    reading = read(ROOT/"reading/result.json")
    require(reading["manifest"] == sha(ROOT/"reading/manifest.json"), "Reading roster differs")
    for arm, expected in (("parent",old),("candidate",pin)):
        path = ROOT/"reading"/(arm+".json")
        record = read(path)
        require(sha(path) == reading["arms"][arm] and record["weights"] == expected
                and record["manifest"] == reading["manifest"], "Reading arm binding differs")
    retention = read(ROOT/"retention/result.json")
    require(retention["registration"] == sha(ROOT/"retention/registration.json")
            and retention["candidate"] == pin and retention["parent"] == old, "Retention comparison differs")
    for name, digest in retention["files"].items():
        require(digest == sha(ROOT/"retention"/name), f"Retention artifact differs: {name}")
    for metric in retention["metrics"].values():
        require(metric["passed"] == (metric["loss"] <= metric["limit"]), "Inconsistent retention threshold")
    require(len(retention["metrics"]) == 11 and retention["passed"] ==
            all(m["passed"] for m in retention["metrics"].values()), "Incomplete retention criteria")
    en = reading["groups"]["en"]
    zh = reading["groups"].get("zh")
    measured = en["arms"]["candidate"]
    n = measured["original"]["questions"]
    d = measured["original"]["exact"] - en["arms"]["parent"]["original"]["exact"]
    margin = measured["original"]["exact"] - measured["exchanged"]["exact"]
    change = en["candidate_minus_parent"]["original"]["exact"]
    require(abs(change["delta"] - d/n) < 1e-12, "Paired English recount differs")
    criteria = dict(english_articles=measured["original"]["articles"] >= 16,
                    chinese_articles=bool(zh and zh["arms"]["candidate"]["original"]["articles"] >= 16),
                    english_exact_gain=d*20 >= n,
                    english_gain_lower_positive=change["ci95"][0] > 0,
                    english_source_margin=margin*20 >= n,
                    chinese_exact_retention=bool(zh and zh["arms"]["candidate"]["original"]["exact"] >=
                                                 zh["arms"]["parent"]["original"]["exact"]-1),
                    retention=retention["passed"])
    files = ("protocol.md", "diagnosis.json", "fit.json", "audit.json", "browser/parity.json",
             "reading/manifest.json", "reading/parent.json", "reading/candidate.json", "reading/result.json",
             "retention/registration.json", "retention/result.json", "old-reading/result.json")
    decision = dict(qualified=all(criteria.values()), weights=pin, parent=old, criteria=criteria,
                    step=release["step"], targets=release["targets"],
                    bindings={name:sha(ROOT/name) for name in files})
    out = ROOT/"decision.json"
    if out.exists():
        require(decision == read(out), "An existing decision differs from the new recount")
    else:
        put(out,decision)
    return decision


def install(decision):
    from research.collect_native_release import copy_atomic
    require(decision["qualified"], "Cannot install a checkpoint that missed the release criteria")
    metadata = read(MODEL/"release.json")
    current = read(ASSETS/"release.json")
    require(current["weights"] in (decision["weights"], decision["parent"]), "Unexpected installed model")
    require(sha(ASSETS/"tokenizer.json") == read(ROOT/"fit.json")["bindings"][str(ASSETS/"tokenizer.json")],
            "Tokenizer differs")
    copy_atomic(MODEL/"model.safetensors", ASSETS/"model.safetensors")
    put(ASSETS/"release.json", dict(metadata,selection=sha(ROOT/"decision.json"),tokenizer=sha(ASSETS/"tokenizer.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha256")
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    decision = select(args.sha256)
    if args.install:
        install(decision)
    print(json.dumps(decision,indent=2))
