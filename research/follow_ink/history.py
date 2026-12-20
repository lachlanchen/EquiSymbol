"""Build the historical exclusion index. Training uses only the published hashes."""

from research.vision_paths import ilm_root
from .study import c, E, R, bindings, norm

ORIGINALS = {
    "open": "df0515d627d27064455cd8911ae57eafafaa0f9e3c3a36876a6ff21e0f64cc0e",
    "direction": "b0122484b8aebfcbd7c62855dd1222b366a90730b52975b58c7d31eb445a0b0a",
    "transfer": "342384598c66293deabcc14f307445d84e18dc5d24b9a438227beea4e5d18aa1",
}


def main():
    ids = set()
    pages = set()
    questions = set()

    def add(x, t, q):
        if x:
            ids.add(c.digest(x))
        pages.add(c.digest(norm(t)))
        questions.add(c.digest(norm(q)))

    for rec in c.consume(c.HOME / "exams/open/material.jsonl.gz", ORIGINALS["open"]):
        if rec["task"] == "mlqa" and rec["mode"] == "intact":
            add(rec["article_id"], rec["source"], rec["question"])
    for rec in c.read(
        ilm_root() / "artifacts/directional_reading_v1/confirmation.json",
        ORIGINALS["direction"],
    ):
        if rec["task"].startswith("mlqa-"):
            add(rec["source_id"], "".join(rec["blocks"]), rec["q"])
    for rec in c.read(
        c.HOME / "answer-prediction/transfer/inputs.json", ORIGINALS["transfer"]
    ):
        for q in rec["questions"]:
            add(None, rec["passage"], q)
    record = dict(
        bindings=bindings(R / "history.py"),
        inputs=ORIGINALS,
        questions=sorted(questions),
        pages=sorted(pages),
        ids=sorted(ids),
    )
    out = E / "history.json"
    c.save(out, record)
    print(c.sha(out), len(ids), len(pages), len(questions))


if __name__ == "__main__":
    main()
