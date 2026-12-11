"""Run the two existing public question tests on the selected native release."""
from pathlib import Path

from radial.native_glyph import ASSETS
from research.native_arc import evaluate as science_questions
from research.native_glyph_data import PUBLIC, RUN, put, read, sha
from research.native_public_qa import evaluate as public_questions
from research.native_public_qa_screened import recount
from research.verify_native_browser import compare


def verify_or_score():
    selected = read(ASSETS / "release.json")
    weights = selected["weights"]
    if sha(ASSETS / "model.safetensors") != weights:
        raise ValueError("Installed checkpoint differs from the release")
    bilingual = read(RUN / "parallel/selection.json")
    expected=bilingual["weights"] if bilingual["qualified"] else bilingual["parent"]
    midpoint_path=Path("evidence/native-balanced-v1/selection.json")
    if midpoint_path.exists():
        midpoint=read(midpoint_path)
        if midpoint["qualified"]:
            expected=midpoint["weights"]
    if weights != expected:
        raise ValueError("Installed checkpoint differs from final comparison")
    key = ("midpoint-" if selected["stage"]=="balanced" else "")+str(selected["step"])
    science = PUBLIC / "arc-challenge" / (key if selected["stage"]=="balanced" else "step-"+key)
    if not (science / "result.json").exists():
        science_questions(ASSETS, science)
    arc = read(science / "result.json")
    if arc["weights"] != weights or sha(science / "likelihoods.jsonl.gz") != arc["likelihoods"]:
        raise ValueError("Science test differs from the checkpoint")
    candidates = [PUBLIC/"terminal"/("public-qa-"+s) for s in ("base","candidate")]
    candidates += [PUBLIC/"source-copy/public-qa", PUBLIC/"terminal/public-qa-selected"]
    general = next((p for p in candidates if (p/"result.json").exists() and read(p/"result.json")["weights"] == weights),None)
    if general is None:
        general = candidates[-1]
        public_questions(ASSETS, general)
    answers = read(general / "result.json")
    if answers["weights"] != weights or sha(general / "answers.jsonl.gz") != answers["answers"]:
        raise ValueError("Generated question responses differ from the release")
    screen = PUBLIC / "source-copy/public-source-exposure.json"
    if general == candidates[-1]:
        recount(general, screen)
    browser = PUBLIC / ("browser-" + key)
    browser.mkdir(parents=True,exist_ok=True)
    if not (browser/"parity.json").exists():
        compare(ASSETS, browser/"parity.json")
    if read(browser/"parity.json")["weights"] != weights:
        raise ValueError("Browser parity tested a different release")
    paths = [Path("models/native-glyph/release.json"), science/"result.json", general/"result.json", general/"exposure-scores.json",
             browser/"parity.json", PUBLIC/"terminal/training.json", PUBLIC/"terminal/crosswoz-examples.json",
             PUBLIC/"source-copy/selection.json",
             Path("evidence/native-parallel-v1/selection.json")]
    if midpoint_path.exists():
        paths.append(midpoint_path)
    put(PUBLIC/"terminal/release-evaluation.json",dict(weights=weights,step=selected["step"],stage=selected["stage"],
        bindings={str(p):sha(p) for p in paths},science=arc["scores"]["all"],questions=answers["tasks"]))
    print("Selected native release checked",selected["stage"],selected["step"],weights,flush=True)


if __name__ == "__main__":
    verify_or_score()
